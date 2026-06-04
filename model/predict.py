"""
predict.py  —— 预测接口（供 Flask/Celery 调用）
特征管线：ESM-2(B,L,480) → AE(B,L,bn) → FE(B,64) → 集成分类器
"""
import os, sys, time, pickle
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.autoencoder import load_autoencoder, encode_all_sequences
from model.feature_extractor import load_feature_extractor, extract_features
from model.ensemble import EnsembleClassifier


class AMPPredictor:
    """单例预测器，启动时加载一次所有模型权重"""
    _instance = None

    def __init__(self, device: str = None):
        self.device          = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded         = False
        self.esm_model       = None
        self.batch_converter = None
        self.ae_model        = None
        self.fe_model        = None
        self.ensemble        = None

    @classmethod
    def get_instance(cls) -> "AMPPredictor":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load_models()
        return cls._instance

    def load_models(self):
        print("[Predictor] 加载模型权重 ...")
        params = {}
        if os.path.exists(config.BEST_PARAMS_PATH):
            with open(config.BEST_PARAMS_PATH, "rb") as f:
                params = pickle.load(f)

        bn    = params.get("bottleneck_dim", config.AE_BOTTLENECK_DIM)
        cnn_f = params.get("cnn_filters",    config.CNN_FILTERS)
        se_r  = params.get("se_ratio",        config.SE_REDUCTION)
        hdims = [int(x) for x in params.get("ae_hidden", "256,128").split(",")]

        # ESM-2
        import esm as esm_lib
        esm_model, alphabet  = esm_lib.pretrained.esm2_t12_35M_UR50D()
        self.esm_model       = esm_model.to(self.device).eval()
        self.batch_converter = alphabet.get_batch_converter()

        # AE
        self.ae_model = load_autoencoder(
            save_path=config.AUTOENCODER_PATH, input_dim=config.AE_INPUT_DIM,
            hidden_dims=hdims, bottleneck_dim=bn, device=self.device,
        )

        # FE
        self.fe_model = load_feature_extractor(
            save_path=config.FE_MODEL_PATH,
            bottleneck_dim=bn, cnn_filters=cnn_f, se_reduction=se_r,
            device=self.device,
        )

        # 集成分类器
        self.ensemble = EnsembleClassifier.load(
            path=config.ENSEMBLE_PATH, device=self.device
        )
        self._loaded = True
        print("[Predictor] 加载完成 ✓")

    @torch.no_grad()
    def _extract_features(self, sequences: list) -> np.ndarray:
        """
        (B 条序列) → (B, 64) 深度特征
        ESM-2 → (B, L, 480) → AE → (B, L, bn) → FE → (B, 64)
        """
        L, D, B = config.MAX_SEQ_LEN, config.ESM_OUTPUT_DIM, len(sequences)

        # ESM-2 token 级特征
        data = [(f"s{i}", s) for i, s in enumerate(sequences)]
        _, _, tokens = self.batch_converter(data)
        rep = self.esm_model(
            tokens.to(self.device), repr_layers=[12],
            return_contacts=False
        )["representations"][12]  # (B, seq_len+2, D)

        # 填充到 (B, L, D)
        esm_feat = np.zeros((B, L, D), dtype=np.float32)
        for i, s in enumerate(sequences):
            seq_len = min(len(s), L)
            esm_feat[i, :seq_len, :] = rep[i, 1: seq_len+1, :].cpu().numpy()

        # AE 按位置编码：(B, L, D) → (B, L, bn)
        encoded = encode_all_sequences(self.ae_model, esm_feat, device=self.device)

        # FE：(B, L, bn) → (B, 64)
        return extract_features(self.fe_model, encoded, device=self.device)

    def predict(self, sequence: str) -> dict:
        if not self._loaded: self.load_models()
        sequence = sequence.strip().upper()
        t0    = time.time()
        feat  = self._extract_features([sequence])
        proba = float(self.ensemble.predict_proba(feat)[0])
        return {
            "sequence":    sequence,
            "label":       "AMP" if proba >= 0.5 else "non-AMP",
            "probability": round(proba, 4),
            "elapsed_ms":  round((time.time() - t0) * 1000, 1),
        }

    def predict_batch(self, sequences: list, batch_size: int = 32) -> list:
        if not self._loaded: self.load_models()
        results = []
        for i in range(0, len(sequences), batch_size):
            batch  = [s.strip().upper() for s in sequences[i: i + batch_size]]
            t0     = time.time()
            feats  = self._extract_features(batch)
            probas = self.ensemble.predict_proba(feats)
            ms     = (time.time() - t0) * 1000 / len(batch)
            for s, p in zip(batch, probas):
                results.append({
                    "sequence":    s,
                    "label":       "AMP" if p >= 0.5 else "non-AMP",
                    "probability": round(float(p), 4),
                    "elapsed_ms":  round(ms, 1),
                })
        return results


def parse_fasta_text(fasta_text: str) -> list:
    seqs, cur = [], ""
    for line in fasta_text.strip().splitlines():
        line = line.strip()
        if not line: continue
        if line.startswith(">"):
            if cur: seqs.append(cur)
            cur = ""
        else:
            cur += line
    if cur: seqs.append(cur)
    return seqs or [fasta_text.strip().replace("\n", "").upper()]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="escAMPpred 快速预测")
    p.add_argument("--seq",   type=str, help="单条氨基酸序列")
    p.add_argument("--fasta", type=str, help="FASTA 文件路径")
    args = p.parse_args()

    predictor = AMPPredictor.get_instance()
    if args.seq:
        r = predictor.predict(args.seq)
        print(f"{r['sequence'][:30]} → {r['label']} ({r['probability']:.4f}) {r['elapsed_ms']:.0f}ms")
    elif args.fasta:
        with open(args.fasta) as f:
            for r in predictor.predict_batch(parse_fasta_text(f.read())):
                print(f"  {r['sequence'][:20]:<20} → {r['label']:<8} ({r['probability']:.4f})")
    else:
        for r in predictor.predict_batch([
            "GIGKFLHSAKKFGKAFVGEIMNS",
            "ACDEFGHIKLMNPQRSTVWY",
        ]):
            print(f"  {r['sequence'][:25]:<25} → {r['label']:<8} {r['probability']:.4f}")
