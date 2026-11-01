"""COMET and the official E2E slot error evaluator."""
import copy
import importlib.util
import os
from pathlib import Path
import sys


def load_ser(cleaning_root, tgen_root):
    sys.path.insert(0, str(Path(tgen_root).resolve()))
    from tgen.data import DA
    spec = importlib.util.spec_from_file_location('e2e_slot_error', Path(cleaning_root) / 'slot_error.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    def score(gold, texts):
        scores = []
        for item, text in zip(gold, texts):
            da = DA.parse_diligent_da(item['mr'])
            detected, expected = evaluator.reclassify_mr(text, da)
            added, missing, wrong, _, _, _ = evaluator.check_output(copy.deepcopy(expected),
                                                                    copy.deepcopy(detected))
            scores.append(100.0 * (added + missing + wrong) / len(da))
        return scores
    return score


def load_comet(config, checkpoint=None, device='cuda:0'):
    import torch
    from comet import load_from_checkpoint
    from huggingface_hub import hf_hub_download
    if checkpoint is None:
        checkpoint = hf_hub_download(config['model'], filename='checkpoints/model.ckpt',
                                     revision=config['revision'])
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    previous = os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    try:
        model = load_from_checkpoint(checkpoint).float().eval()
    finally:
        if previous is None:
            os.environ.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
        else:
            os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = previous
    def score(gold, texts):
        data = [dict(src=g['src'], ref=g['reference'], mt=text) for g, text in zip(gold, texts)]
        options = dict(batch_size=config['batch_size'], mc_dropout=0,
                       progress_bar=False, num_workers=0, length_batching=True)
        if device == 'cpu':
            options.update(gpus=0, accelerator='cpu')
        else:
            options.update(gpus=1, accelerator='gpu', devices=[int(device.split(':')[-1])])
        return [100 * float(s) for s in model.predict(data, **options).scores]
    return score
