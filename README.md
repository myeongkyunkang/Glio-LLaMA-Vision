# Glio-LLaMA-Vision
npj Digital Medicine. "A robust vision language model for molecular status prediction and radiology report generation in adult-type diffuse gliomas"

## Preparations

Follow the instructions on the official [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) repository to ensure you have access to the official Llama model weights.
Once you have confirmed access, download the weights to your local machine.
Afterward, download the vision encoder [medcap-textplus-pmcoa-patients-llama3.1](https://huggingface.co/myeongkyunkang/medcap-textplus-pmcoa-patients-llama3.1) to your local machine.

## Fine-tuning recipe

```
python
import os
GPU='0,1'
NUM_GPU=len(GPU.split(','))
master_port=29500
name='glio'
vision='biomedclip'
epochs=10
data_dir='./data'
llama_dir='./models/llama3/Llama-3.1-8B-Instruct'
pretrained_medcap='./medcap-textplus-pmcoa-patients-llama3.1/meta_model_0.pt'
result_dir='./results'
cmd=f"PYTHONPATH=./ CUDA_VISIBLE_DEVICES={GPU} python torchtune/_cli/tune.py run --master_port {master_port} --nproc_per_node {NUM_GPU} full_finetune_distributed --config recipes/configs/llama3_1/8B_full.yaml \
    epochs={epochs} \
    batch_size=2 \
    gradient_accumulation_steps=1 \
    optimizer.lr=2e-5 \
    vision={vision} \
    dataset._component_=torchtune.datasets.chat_dataset \
    dataset.source={data_dir}/{name}_train.json \
    dataset.conversation_style=sharegpt \
    dataset.max_seq_len=500 \
    tokenizer.path={llama_dir}/original/tokenizer.model \
    checkpointer.checkpoint_dir={llama_dir} \
    vision_checkpoint={pretrained_medcap} \
    checkpointer.output_dir={result_dir}/{name}_{vision}/checkpoint \
    metric_logger.log_dir={result_dir}/{name}_{vision}/log \
    output_dir={result_dir}/{name}_{vision}"
print(cmd)
os.system(cmd)
```

## Radiology report generation

```
python
import os
GPU=0
name='glio'
vision='biomedclip'
epochs=10
data_dir='./data'
llama_dir='./models/llama3/Llama-3.1-8B-Instruct'
result_dir='./results'
vqa_type='no_cond_desc_no_image'
epoch=9
cmd=f"PYTHONPATH=./ CUDA_VISIBLE_DEVICES={GPU} python torchtune/_cli/tune.py run recipes/generate.py --config recipes/configs/custom_generation_config.yaml \
    test_glio=True \
    vqa_type={vqa_type} \
    seed=1 \
    max_new_tokens=500 \
    top_k=null \
    temperature=0 \
    vision={vision} \
    dataset_source={data_dir}/{name}_test.json \
    dataset_conversation_style=sharegpt \
    dataset_max_seq_len=500 \
    tokenizer.path={llama_dir}/original/tokenizer.model \
    checkpointer.checkpoint_dir={llama_dir} \
    vision_checkpoint={result_dir}/{name}_{vision}/checkpoint/meta_model_{epoch}.pt \
    output_dir={result_dir}/{name}_{vision}"
print(cmd)
os.system(cmd)
```

## Classification

Please refer to [README.md](classifier/README.md)

## Data structure

```
[
    {
        "conversations": [
            {
                "from": "human",
                "value": "Age: XX\nSex: male\n\n①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①①"
            },
            {
                "from": "gpt",
                "value": "A patient ... The isocitrate dehydrogenase (IDH) mutation status indicates IDH-wildtype glioblastoma."
            }
        ],
        "image": "XXXXX",
        "meta": "dir=[DATA_DIR];subdir=T1,T2,FLAIR,T1C;num=XX;label=1;example=XXXXX_0001.png"
    },
    ...
```

```
data/
└── XXXXX/
    ├── T1/
    │   ├── XXXXX_0001.png
    │   ├── ...
    ├── T2/
    │   ├── XXXXX_0001.png
    │   ├── ...
    ├── FLAIR/
    │   ├── XXXXX_0001.png
    │   ├── ...
    └── T1C/
        ├── XXXXX_0001.png
        ├── ...
```

## Pretrained model for fine-tuning

<table><tbody>
<tr><td>*-text+ datasets</td>
<td><a href="https://huggingface.co/myeongkyunkang/medcap-textplus-pmcoa-patients-llama3.1">download</a></td></tr>
</tbody></table>

## Requirements

```
conda create -n glio python=3.10 -y
source activate glio

pip install pip==24.0 setuptools==69.5.1 packaging==24.0 numpy==1.26.2
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

pip install torchtune==0.2.1
pip uninstall torchtune -y
pip install bitsandbytes

pip install pandas scikit-learn
pip install "git+https://github.com/salaniz/pycocoevalcap.git"
pip install open_clip_torch==2.24.0 transformers==4.43.3

pip install accelerate
```

# Citation
If you find this repository useful in your research, please cite:
```
@article{park2026robust,
  title={A robust vision language model for molecular status prediction and radiology report generation in adult-type diffuse gliomas},
  author={Park, Yae Won and Kang, Myeongkyun and Ryu, Huiseung and Han, Kyunghwa and Sim, Yongsik and Park, Ji Eun and Chang, Jong Hee and Kim, Se Hoon and Lee, Seung-Koo and Park, Sang Hyun and others},
  journal={npj Digital Medicine},
  year={2026},
  publisher={Nature Publishing Group UK London}
}
```

## Acknowledgements

Thanks to works below for their implementations which were useful for this work.
[medcap](https://github.com/myeongkyunkang/medcap),
[torchtune](https://github.com/pytorch/torchtune/tree/v0.2.1),
[BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
