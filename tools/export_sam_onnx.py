"""Exporta MobileSAM (pesos de ultralytics) a dos modelos ONNX: encoder + decoder.

Uso (solo para desarrolladores; la app descarga los .onnx ya exportados):
    pip install ultralytics onnx onnxscript
    python tools/export_sam_onnx.py --out models/
"""
import argparse
from pathlib import Path

import torch
from torch import nn


class Decoder(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.pe = sam.prompt_encoder
        self.dec = sam.mask_decoder

    def forward(self, image_embeddings, point_coords, point_labels):
        # point_coords en el espacio 1024 de SAM; point_labels: 1 incluir, 0 excluir, -1 relleno
        pts = point_coords + 0.5
        emb = self.pe.pe_layer._pe_encoding(pts / 1024.0)
        lab = point_labels.unsqueeze(-1)
        emb = emb * (lab != -1)
        emb = emb + self.pe.not_a_point_embed.weight * (lab == -1)
        emb = emb + self.pe.point_embeddings[0].weight * (lab == 0)
        emb = emb + self.pe.point_embeddings[1].weight * (lab == 1)
        dense = self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, 64, 64)
        masks, iou = self.dec.predict_masks(image_embeddings, self.pe.get_dense_pe(), emb, dense)
        return masks, iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="mobile_sam.pt")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    from ultralytics import SAM
    from ultralytics.nn.modules import transformer

    def ln2d(self, x):  # versión exportable (sin shapes dinámicos)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]

    transformer.LayerNorm2d.forward = ln2d

    sam =SAM(a.weights).model.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(sam.image_encoder, torch.randn(1, 3, 1024, 1024), out / "sam_encoder.onnx",
                          input_names=["image"], output_names=["embeddings"], opset_version=17, dynamo=False)
        torch.onnx.export(Decoder(sam), (torch.randn(1, 256, 64, 64), torch.rand(1, 3, 2) * 1024,
                                         torch.tensor([[1.0, 0.0, -1.0]])),
                          out / "sam_decoder.onnx", input_names=["embeddings", "point_coords", "point_labels"],
                          output_names=["masks", "iou"], opset_version=17, dynamo=False,
                          dynamic_axes={"point_coords": {1: "n"}, "point_labels": {1: "n"}})
    print("ok ->", out)


if __name__ == "__main__":
    main()
