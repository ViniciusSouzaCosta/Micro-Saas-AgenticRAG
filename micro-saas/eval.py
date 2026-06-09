import argparse
import json
import unicodedata
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any
from rouge_score import rouge_scorer
from agent import criar_agente_cidadao, db

try:
    from bert_score import score as bertscore_score
except Exception:
    bertscore_score = None


# ==================== PIPELINE STAGE: EVALUATION CONFIGURATION ====================


@dataclass
class EvalSample:
    question: str
    reference_answer: str
    expected_evidence: list[str]
    modulo_filtro: str | None = None


DEFAULT_SAMPLES: list[EvalSample] = [
    EvalSample(
        question="O governo pode cobrar um imposto novo no mesmo dia em que a lei foi aprovada?",
        reference_answer=(
            "Em regra, nao. A Constituicao exige anterioridade, ou seja, a cobranca "
            "do tributo deve respeitar o exercicio financeiro seguinte e/ou noventena, "
            "salvo excecoes constitucionais."
        ),
        expected_evidence=["anterioridade", "noventena", "exercicio financeiro"],
        modulo_filtro="Modulo Tributario",
    ),
    EvalSample(
        question="Posso ser preso por divida civil comum?",
        reference_answer=(
            "Nao, salvo a excecao de divida de alimentos, conforme as garantias de "
            "direitos fundamentais."
        ),
        expected_evidence=["prisao civil", "alimentos", "direitos fundamentais"],
        modulo_filtro="Modulo Direitos Fundamentais",
    ),
    EvalSample(
        question="A livre iniciativa e um principio da ordem economica?",
        reference_answer=(
            "Sim. A ordem economica constitucional se funda na valorizacao do trabalho "
            "humano e na livre iniciativa."
        ),
        expected_evidence=["livre iniciativa", "ordem economica"],
        modulo_filtro="Modulo Ordem Economica",
    ),
    EvalSample(
        question="O que significa dignidade da pessoa humana na Constituicao?",
        reference_answer=(
            "E um fundamento da Republica e orienta a protecao dos direitos fundamentais "
            "em interpretacao pro-cidadao."
        ),
        expected_evidence=["dignidade da pessoa humana", "fundamentos"],
        modulo_filtro="Modulo Direitos Fundamentais",
    ),
    EvalSample(
        question="A administracao publica deve seguir quais principios basicos?",
        reference_answer=(
            "Deve observar legalidade, impessoalidade, moralidade, publicidade e eficiencia."
        ),
        expected_evidence=["legalidade", "impessoalidade", "moralidade", "publicidade", "eficiencia"],
        modulo_filtro="Modulo Administracao Publica",
    ),
]


# ==================== PIPELINE STAGE: RETRIEVAL EVALUATION ====================


def _normalize(text: str) -> str:
    text = unicodedata.normalize('NFD', text)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return text.casefold()


def _is_relevant(doc_text: str, evidence_terms: list[str]) -> bool:
    lowered = _normalize(doc_text)
    return any(_normalize(term) in lowered for term in evidence_terms)


def evaluate_retrieval(samples: list[EvalSample], k: int) -> dict[str, Any]:
    hits = 0
    reciprocal_ranks: list[float] = []
    per_question: list[dict[str, Any]] = []
    retrieval_errors: list[str] = []

    for sample in samples:
        kwargs: dict[str, Any] = {}
        if sample.modulo_filtro:
            kwargs["filter"] = {"modulo": sample.modulo_filtro}

        try:
            docs = db.similarity_search(sample.question, k=k, **kwargs)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            retrieval_errors.append(err)
            reciprocal_ranks.append(0.0)
            per_question.append(
                {
                    "question": sample.question,
                    "hit": False,
                    "first_relevant_rank": None,
                    "reciprocal_rank": 0.0,
                    "error": err,
                }
            )
            continue

        first_relevant_rank = None
        for idx, doc in enumerate(docs, start=1):
            if _is_relevant(doc.page_content, sample.expected_evidence):
                first_relevant_rank = idx
                break

        hit = first_relevant_rank is not None
        rr = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
        hits += int(hit)
        reciprocal_ranks.append(rr)

        per_question.append(
            {
                "question": sample.question,
                "hit": hit,
                "first_relevant_rank": first_relevant_rank,
                "reciprocal_rank": rr,
            }
        )

    total = len(samples)
    return {
        "recall_at_k": hits / total if total else 0.0,
        "mrr": mean(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "k": k,
        "num_samples": total,
        "errors": retrieval_errors,
        "details": per_question,
    }


# ==================== PIPELINE STAGE: GENERATION EVALUATION ====================


def evaluate_generation(
    samples: list[EvalSample],
    skip_bertscore: bool,
) -> dict[str, Any]:
    agente = criar_agente_cidadao()
    rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    predictions: list[str] = []
    references: list[str] = []
    details: list[dict[str, Any]] = []

    for sample in samples:
        error_msg = None
        try:
            output = agente.invoke({"input": sample.question})
            answer = output.get("output", "")
        except Exception as exc:
            answer = ""
            error_msg = f"{type(exc).__name__}: {exc}"

        predictions.append(answer)
        references.append(sample.reference_answer)

        scores = rouge.score(sample.reference_answer, answer)
        details.append(
            {
                "question": sample.question,
                "prediction": answer,
                "reference": sample.reference_answer,
                "error": error_msg,
                "rouge1_f1": scores["rouge1"].fmeasure,
                "rouge2_f1": scores["rouge2"].fmeasure,
                "rougeL_f1": scores["rougeL"].fmeasure,
            }
        )

    rouge1_list = [d["rouge1_f1"] for d in details]
    rouge2_list = [d["rouge2_f1"] for d in details]
    rougel_list = [d["rougeL_f1"] for d in details]

    result: dict[str, Any] = {
        "rouge": {
            "rouge1_f1_mean": mean(rouge1_list) if rouge1_list else 0.0,
            "rouge2_f1_mean": mean(rouge2_list) if rouge2_list else 0.0,
            "rougeL_f1_mean": mean(rougel_list) if rougel_list else 0.0,
        },
        "details": details,
    }

    if skip_bertscore:
        result["bertscore"] = {"skipped": True}
        return result

    if bertscore_score is None:
        result["bertscore"] = {
            "skipped": True,
            "reason": "Pacote bert-score nao esta disponivel no ambiente.",
        }
        return result

    precision, recall, f1 = bertscore_score(predictions, references, lang="pt", verbose=False)
    result["bertscore"] = {
        "precision_mean": float(precision.mean().item()),
        "recall_mean": float(recall.mean().item()),
        "f1_mean": float(f1.mean().item()),
    }
    return result


# ==================== PIPELINE STAGE: EXECUTION ENTRYPOINT ====================


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    samples = DEFAULT_SAMPLES[: args.sample_size] if args.sample_size else DEFAULT_SAMPLES

    retrieval_metrics = evaluate_retrieval(samples=samples, k=args.k)

    output: dict[str, Any] = {
        "config": {
            "k": args.k,
            "sample_size": len(samples),
            "skip_generation": args.skip_generation,
            "skip_bertscore": args.skip_bertscore,
        },
        "retrieval": retrieval_metrics,
        "samples": [asdict(s) for s in samples],
    }

    if not args.skip_generation:
        output["generation"] = evaluate_generation(samples, skip_bertscore=args.skip_bertscore)

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Avalia o agente com Recall@k, MRR, ROUGE e BERTScore em uma amostra local."
    )
    parser.add_argument("--k", type=int, default=3, help="Valor de k para Recall@k e MRR.")
    parser.add_argument("--sample-size", type=int, default=0, help="Usa apenas os N primeiros samples.")
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Calcula apenas metricas de retrieval (nao chama o LLM).",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Pula BERTScore para execucao mais leve.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Caminho opcional para salvar o resultado em JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_evaluation(args)

    print("\n=== RESULTADO DA AVALIACAO ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nResultado salvo em: {args.output_json}")


if __name__ == "__main__":
    main()