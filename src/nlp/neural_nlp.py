"""Çok Dilli Transformer (Sentence-BERT / MiniLM) Anlamsal Gömme ve Nöral Duygu Modülü.

Yerel önbellekte bulunan `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
(Türkçe + İngilizce 384 boyutlu Transformer gömme modeli) ile:
1. Başlık ve kanca metinlerinden 384 boyutlu anlamsal vektörler üretir.
2. Sıfır-atış (zero-shot) anlamsal çapa (anchor) kosinüs benzerliğiyle:
   - Nöral duygu polaritesi ve yoğunluğu (sözlük tabanlı duygu analiziyle kıyaslanabilir)
   - Merak/kanca niyeti benzerliği
   - Pratik bilgi/tarif/rehber niyeti benzerliği hesaplar.
3. İnternet bağlantısı olmadan (`local_files_only=True`) çalışır; model kurulu değilse
   zarif biçimde devre dışı kalır.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

NEURAL_FEATURE_NAMES = [
    "neural_sentiment_polarity",
    "neural_sentiment_intensity",
    "neural_curiosity_sim",
    "neural_howto_sim",
]

NEURAL_FEATURE_LABELS_TR = {
    "neural_sentiment_polarity": "Nöral (Transformer) Duygu Polaritesi",
    "neural_sentiment_intensity": "Nöral (Transformer) Duygu Yoğunluğu",
    "neural_curiosity_sim": "Nöral Merak / Kanca Benzerliği",
    "neural_howto_sim": "Nöral Pratik İpucu / Tarif Benzerliği",
}

_ANCHOR_PROTOTYPES = {
    "pos": "harika muhteşem lezzetli çok güzel eğlenceli başarılı efsane pratik mükemmel amazing awesome great",
    "neg": "hata yanlış tuzak tehlike zarar başarısız kriz sakın yapma kötü berbat mistake trap warning never",
    "curiosity": "biliyor muydun gizli sır kimse bilmiyor neden nasıl şaşırtıcı ilginç gerçek secret nobody knows why how",
    "howto": "pratik tarif hızlı yöntem ipucu taktik nasıl yapılır rehber adım adım eğitim tutorial recipe tips guide",
}

_MODEL_CACHE: Optional[Any] = None
_ANCHOR_VECS_CACHE: Optional[Dict[str, np.ndarray]] = None
_MODEL_UNAVAILABLE: bool = False


def is_neural_nlp_available() -> bool:
    """Çok dilli Transformer modelinin yüklenebilir olup olmadığını döndürür."""
    return _get_model() is not None


def _get_model() -> Optional[Any]:
    global _MODEL_CACHE, _MODEL_UNAVAILABLE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if _MODEL_UNAVAILABLE:
        return None

    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        try:
            _MODEL_CACHE = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except Exception:
            # Yerel önbellekte yoksa (internet olan makinede) indirerek dene
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
            _MODEL_CACHE = SentenceTransformer(MODEL_NAME)
        return _MODEL_CACHE
    except Exception as exc:
        logger.warning("Çok dilli Transformer modeli yüklenemedi (%s); sözlük NLP ile devam edilecek.", exc)
        _MODEL_UNAVAILABLE = True
        return None


def _get_anchor_vectors() -> Optional[Dict[str, np.ndarray]]:
    global _ANCHOR_VECS_CACHE
    if _ANCHOR_VECS_CACHE is not None:
        return _ANCHOR_VECS_CACHE
    model = _get_model()
    if model is None:
        return None

    keys = list(_ANCHOR_PROTOTYPES.keys())
    vecs = model.encode(
        [_ANCHOR_PROTOTYPES[k] for k in keys],
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    _ANCHOR_VECS_CACHE = {k: np.asarray(v, dtype=np.float32) for k, v in zip(keys, vecs)}
    return _ANCHOR_VECS_CACHE


def encode_texts(texts: List[str]) -> Optional[np.ndarray]:
    """Metin listesini L2-normalize 384 boyutlu Transformer vektörlerine dönüştürür."""
    model = _get_model()
    if model is None or not texts:
        return None
    clean_list = [str(t or "").strip() or "boş" for t in texts]
    emb = model.encode(
        clean_list,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def compute_neural_semantic_features(embeddings: np.ndarray) -> pd.DataFrame:
    """384 boyutlu gömmelerden 4 yorumlanabilir nöral duygu/niyet özniteliği çıkarır."""
    anchors = _get_anchor_vectors()
    if anchors is None or embeddings is None or len(embeddings) == 0:
        return pd.DataFrame(columns=NEURAL_FEATURE_NAMES)

    pos_sim = embeddings @ anchors["pos"]
    neg_sim = embeddings @ anchors["neg"]
    polarity = np.clip((pos_sim - neg_sim) * 3.0, -1.0, 1.0)
    intensity = np.clip(np.abs(polarity), 0.0, 1.0)
    cur_sim = np.clip(embeddings @ anchors["curiosity"], -1.0, 1.0)
    how_sim = np.clip(embeddings @ anchors["howto"], -1.0, 1.0)

    return pd.DataFrame(
        {
            "neural_sentiment_polarity": np.round(polarity.astype(float), 4),
            "neural_sentiment_intensity": np.round(intensity.astype(float), 4),
            "neural_curiosity_sim": np.round(cur_sim.astype(float), 4),
            "neural_howto_sim": np.round(how_sim.astype(float), 4),
        },
        columns=NEURAL_FEATURE_NAMES,
    )


def analyze_single_neural_text(title: str, hook_text: str) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]]]:
    """Tek bir video taslağı için 384-d gömme ve 4 nöral anlamsal öznitelik döndürür."""
    combined = f"{title or ''} | {hook_text or ''}".strip()
    emb = encode_texts([combined])
    if emb is None:
        return None, None
    sem_df = compute_neural_semantic_features(emb)
    return emb, {k: float(sem_df.iloc[0][k]) for k in NEURAL_FEATURE_NAMES}


def compare_lexicon_vs_neural_sentiment(
    lexicon_polarities: np.ndarray,
    neural_polarities: np.ndarray,
    virality_scores: np.ndarray,
) -> Dict[str, Any]:
    """Sözlük tabanlı duygu analizi ile Transformer nöral duygu analizini kıyaslar."""
    lex = np.asarray(lexicon_polarities, dtype=float)
    neu = np.asarray(neural_polarities, dtype=float)
    y = np.asarray(virality_scores, dtype=float)

    def _to_class(arr: np.ndarray, thresh: float = 0.15) -> np.ndarray:
        return np.where(arr >= thresh, 1, np.where(arr <= -thresh, -1, 0))

    lex_cls = _to_class(lex, thresh=0.2)
    neu_cls = _to_class(neu, thresh=0.12)
    agreement_pct = round(float(np.mean(lex_cls == neu_cls) * 100.0), 2)

    lex_neu_r = float(stats.pearsonr(lex, neu)[0]) if np.std(lex) > 1e-9 and np.std(neu) > 1e-9 else 0.0
    lex_y_r, lex_y_p = stats.pearsonr(lex, y) if np.std(lex) > 1e-9 else (0.0, 1.0)
    neu_y_r, neu_y_p = stats.pearsonr(neu, y) if np.std(neu) > 1e-9 else (0.0, 1.0)

    return {
        "model_name": MODEL_NAME,
        "embedding_dim": 384,
        "n_evaluated": int(len(y)),
        "class_agreement_pct": agreement_pct,
        "lexicon_vs_neural_r": round(lex_neu_r, 4),
        "lexicon_vs_virality_r": round(float(lex_y_r), 4),
        "lexicon_vs_virality_p": float(f"{lex_y_p:.3e}"),
        "neural_vs_virality_r": round(float(neu_y_r), 4),
        "neural_vs_virality_p": float(f"{neu_y_p:.3e}"),
        "lexicon_nonzero_pct": round(float(np.mean(np.abs(lex) > 0.05) * 100.0), 1),
        "neural_nonzero_pct": round(float(np.mean(np.abs(neu) > 0.05) * 100.0), 1),
    }
