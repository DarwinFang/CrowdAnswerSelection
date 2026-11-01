import numpy as np


def embed(texts, config, device='cuda:0'):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config.get('revision'))
    model = AutoModel.from_pretrained(config['model'], revision=config.get('revision'),
                                      torch_dtype=torch.float32).eval().to(device)
    result = []
    for start in range(0, len(texts), config['batch_size']):
        batch = [config['prefix'] + text for text in texts[start:start + config['batch_size']]]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=config['max_length'],
                           return_tensors='pt').to(device)
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).bool()
            pooled = hidden.masked_fill(~mask, 0).sum(1) / mask.sum(1)
            result.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy())
    return np.concatenate(result)
