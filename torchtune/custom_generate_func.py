import numpy as np
import os
import re
import torch
from copy import deepcopy
from tqdm import tqdm

from torchtune.datasets._chat import chat_dataset

VISION_TOKENS = '①' * 50

VQA_CACHE = {}


def sample_to_prompt(_sample, ds, calc_next_num_token=False):
    _sample_prepared = ds._prepare_sample(_sample)
    image = _sample_prepared.get("image", None)
    prompt = ds._tokenizer.decode(_sample_prepared['tokens'])
    if prompt.endswith('<|eot_id|>'):
        prompt = prompt[:-len('<|eot_id|>')]  # remove <|eot_id|>        

    if calc_next_num_token:
        __sample = deepcopy(_sample)
        __sample['image'], __sample['meta'] = '', ''  # for faster _prepare_sample
        __sample['conversations'].append({"from": "human", "value": ""})
        __sample['conversations'].append({"from": "gpt", "value": ""})
        _prompt, _ = sample_to_prompt(__sample, ds, calc_next_num_token=False)
        return prompt, image, len(ds._tokenizer.encode(_prompt))

    return prompt, image


def vqa(question, filename, image_dir, recipe, cfg, ds, vqa_type='no_cond_desc', image=None, answer_max_new_tokens=20, vision_tokens=VISION_TOKENS):
    if vqa_type not in ['no_cond_desc', 'no_cond_desc_no_image', 'cond_desc', 'cond_desc_no_image', 'omit']:
        raise ValueError('Invalid vqa_type:', vqa_type)

    ori_max_new_tokens = cfg.max_new_tokens  # save max_new_tokens

    _sample = {"conversations": [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}], "image": "", "meta": ""}

    # load image
    if image is None:
        _sample['image'], _sample['meta'] = filename, f'dir={image_dir}'
        _, image = sample_to_prompt(_sample, ds)
        image = image.to(device=recipe._device, dtype=recipe._dtype).unsqueeze(0)

    # make prompt
    _sample['image'], _sample['meta'] = '', ''  # for faster _prepare_sample
    _sample['conversations'][0]['value'] = vision_tokens
    _sample['conversations'][1]['value'] = ''  # remove answer

    if vqa_type in ['no_cond_desc', 'no_cond_desc_no_image']:
        global VQA_CACHE
        if f'{image_dir}/{filename}' in VQA_CACHE:
            generated_text = VQA_CACHE[f'{image_dir}/{filename}']
        else:
            cfg.prompt, _, next_num_token = sample_to_prompt(_sample, ds, calc_next_num_token=True)
            cfg.max_new_tokens = min(ds.max_seq_len - (next_num_token + len(ds._tokenizer.encode(question)) + 5), ori_max_new_tokens)  # reduce max_new_tokens (5 for spares)
            generated_text = recipe.generate(cfg=cfg, image=image)
            VQA_CACHE[f'{image_dir}/{filename}'] = generated_text
    elif vqa_type in ['cond_desc', 'cond_desc_no_image']:
        __sample = deepcopy(_sample)
        __sample['conversations'][1]['value'] = '...'
        __sample['conversations'].append({"from": "human", "value": f'Describe the image to answer the question: {question}'})  # Though the number of tokens increases, VISION_TOKENS will be removed.
        __sample['conversations'].append({"from": "gpt", "value": ""})
        cfg.prompt, _, next_num_token = sample_to_prompt(__sample, ds, calc_next_num_token=True)
        cfg.max_new_tokens = min(ds.max_seq_len - (next_num_token + len(ds._tokenizer.encode(question)) + 5), ori_max_new_tokens)  # reduce max_new_tokens (5 for spares)
        generated_text = recipe.generate(cfg=cfg, image=image)
    elif vqa_type == 'omit':
        generated_text = '...'

    if vqa_type in ['no_cond_desc_no_image', 'cond_desc_no_image']:
        _sample['conversations'][0]['value'] = 'Describe the image.'  # replace VISION_TOKENS
        image = None

    # make prompt
    _sample['conversations'][1]['value'] = generated_text
    _sample['conversations'].append({"from": "human", "value": question})
    _sample['conversations'].append({"from": "gpt", "value": ""})
    cfg.prompt, _ = sample_to_prompt(_sample, ds)

    cfg.max_new_tokens = min(answer_max_new_tokens, ori_max_new_tokens)  # maybe enough for an answer

    generated_text = recipe.generate(cfg=cfg, image=image)

    cfg.max_new_tokens = ori_max_new_tokens  # rollback max_new_tokens

    return generated_text, cfg.prompt


@torch.no_grad()
def test_glio(recipe, cfg):
    visual = recipe._model.visual
    projector = recipe._model.projector
    recipe._model.skip_visual = True

    ckpt_name = os.path.basename(cfg.vision_checkpoint).split(".")[0]

    test_ds = chat_dataset(
        tokenizer=recipe._tokenizer,
        source=cfg.dataset_source,
        conversation_style=cfg.dataset_conversation_style,
        max_seq_len=cfg.dataset_max_seq_len,
        train_on_input=True,
        vision=cfg.get('vision', ''),
    )

    # use all slices during evaluation
    test_ds.all_slices = True

    def preproces(ds):
        out_samples = []
        for sample in tqdm(ds._data):
            image = ds._prepare_sample(sample)['image']
            num_slices = image.shape[0]
            image = visual(image.to(device=recipe._device, dtype=recipe._dtype))
            image = projector(image)
            image = image.reshape(1, num_slices, -1).mean(dim=1)
            image = image.reshape(1, -1, 4096)
            image = image.detach().cpu().float().numpy()
            molecular, age, sex = sample['conversations'][1]['value'].split(',')
            molecular = int(molecular)
            out_samples.append((image, (molecular, sample['image'], age, sex)))
        return np.array(out_samples, dtype=object)

    # extract projector-level features
    test_samples = preproces(test_ds)

    # convert to tensor
    test_samples_tensor = [(torch.tensor(s[0]).to(device=recipe._device, dtype=recipe._dtype), s[1]) for s in test_samples]

    ########################################
    # run vqa
    print('run vqa ...')

    def run_vqa(question, outputs, labels):
        out_dict = {'image': [], 'instruction': [], 'output': [], 'generated': [], 'option_A': [], 'option_B': [], 'predict': [], 'correct': []}

        for image, (label, image_key, age, sex) in tqdm(test_samples_tensor):
            if label not in [ll for l in labels for ll in l]:
                continue

            option_A, option_B = outputs[0], outputs[1]

            _question = f"Question: {question}\nA. {option_A}\nB. {option_B}\n\n"
            _question += 'Based on the description, respond with only the letter of the correct option from the given choices, starting with "The correct answer is [A or B]".'

            generated_text, prompt = vqa(_question, filename=image_key, image_dir='',
                                         recipe=recipe, cfg=cfg, ds=test_ds,
                                         vqa_type=cfg.vqa_type, image=image, vision_tokens=f'Age: {age}\nSex: {sex}\n\n' + VISION_TOKENS)

            if cfg.get('debug', False):
                print('=' * 20)
                print(image_key)
                print(prompt)
                print(generated_text)

            if label in labels[0]:
                output = option_A
            elif label in labels[1]:
                output = option_B
            else:
                raise ValueError('')

            try:
                match = re.search(r'the correct answer is (\w+)', generated_text.strip(), re.IGNORECASE)
                predict = match.group(1)[0].upper()  # leave to raise an error
                correct = ['A', 'B'].index(predict) == [option_A, option_B].index(output)
            except:
                print('Error predict:', generated_text)
                predict = ''
                correct = 0

            out_dict['image'].append(image_key)
            out_dict['instruction'].append(prompt)
            out_dict['output'].append(output)
            out_dict['generated'].append(generated_text)

            out_dict['option_A'].append(option_A)
            out_dict['option_B'].append(option_B)
            out_dict['predict'].append(predict)
            out_dict['correct'].append(correct)

        acc = np.mean(out_dict['correct'])
        print(f' * Acc: {acc}')

        return acc, out_dict

    question = 'Derive isocitrate dehydrogenase (IDH) mutation status.'
    outputs = ('oligodendroglioma (IDH-mutant and 1p/19q codeleted) or IDH-mutant astrocytoma', 'IDH-wildtype glioblastoma')
    labels = ((0,), (2,))

    acc, out_dict = run_vqa(question, outputs, labels)
    save_path = os.path.join(cfg.output_dir, f'brain-{cfg.vqa_type}-{ckpt_name}-{round(acc, 4)}.csv')
    pd.DataFrame(out_dict).to_csv(save_path, index=False, encoding='utf-8-sig')
