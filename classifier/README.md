### Fine-tuning recipes

```
CUDA_VISIBLE_DEVICES=0 python main.py \
    --lp \
    --resume ./results/glio_biomedclip/checkpoint/meta_model.pt \
    --result ./results_classifier
```