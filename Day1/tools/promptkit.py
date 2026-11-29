"""Misura approssimata dell'aderenza al prompt: presenza di attributi via CLIP zero-shot (coppia 'con X' / 'senza X').
E' un indicatore, non una verita': va sempre affiancato all'ispezione visiva delle griglie."""

import numpy as np, torch

_M = {}
_t = lambda x: x if torch.is_tensor(x) else x.pooler_output  # transformers 5 restituisce un oggetto


def _clip():
    if "m" not in _M:
        from transformers import CLIPModel, CLIPProcessor

        _M["m"] = (
            CLIPModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16)
            .cuda()
            .eval()
        )
        _M["p"] = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    return _M["m"], _M["p"]


@torch.no_grad()
def attribute_presence(images, attrs, batch=16):
    """images: lista PIL. attrs: dict nome -> (frase_positiva, frase_negativa). Ritorna array (n_img, n_attr) con P(attributo presente)."""
    m, p = _clip()
    names = list(attrs)
    txt = [t for n in names for t in attrs[n]]
    ti = p(text=txt, return_tensors="pt", padding=True).to("cuda")
    tf = _t(m.get_text_features(**ti))
    tf = tf / tf.norm(dim=-1, keepdim=True)
    out = []
    for i in range(0, len(images), batch):
        ii = p(images=images[i : i + batch], return_tensors="pt").to("cuda")
        f = _t(m.get_image_features(pixel_values=ii.pixel_values.half()))
        f = f / f.norm(dim=-1, keepdim=True)
        lg = 100 * f @ tf.T
        lg = lg.view(len(f), len(names), 2).float().softmax(-1)[:, :, 0]
        out.append(lg.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def clip_similarity(images, text, batch=16):
    m, p = _clip()
    ti = p(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77).to("cuda")
    tf = _t(m.get_text_features(**ti))
    tf = tf / tf.norm(dim=-1, keepdim=True)
    s = []
    for i in range(0, len(images), batch):
        ii = p(images=images[i : i + batch], return_tensors="pt").to("cuda")
        f = _t(m.get_image_features(pixel_values=ii.pixel_values.half()))
        f = f / f.norm(dim=-1, keepdim=True)
        s += (f @ tf.T)[:, 0].float().cpu().tolist()
    return np.array(s)
