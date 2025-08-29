# Environment setup
import os
import json
import json5
from uuid import UUID
import asyncio
import nest_asyncio
from dotenv import load_dotenv

nest_asyncio.apply()
load_dotenv(".env")  # Load your OpenAI API key from .env file

from pathlib import Path
import pathlib

from lmi import CommonLLMNames
from paperqa.settings import Settings
from paperqa import ask
from paperqa.agents.main import agent_query
from paperqa.agents.search import get_directory_index

from aviary.envs.litqa.env import GradablePaperQAEnvironment
from ldp.agent import SimpleAgent
from ldp.alg import Evaluator, EvaluatorConfig, MeanMetricsCallback
from aviary.env import TaskDataset
from aviary.envs.litqa.task import TASK_DATASET_NAME

async def main():
    llm_llama = "llamafile/my-llama-model"
    llm_openai = CommonLLMNames.OPENAI_TEST.value

    from paperqa.prompts import (
        CONTEXT_INNER_PROMPT,
        CONTEXT_OUTER_PROMPT,
        citation_prompt,
        default_system_prompt,
        env_reset_prompt,
        env_system_prompt,
        qa_prompt,
        select_paper_prompt,
        structured_citation_prompt,
        summary_json_prompt,
        summary_json_system_prompt,
        summary_prompt,
    )
    from paperqa.settings import (
        AgentSettings,
        AnswerSettings,
        IndexSettings,
        ParsingSettings,
        PromptSettings,
        Settings,
    )

    settings = Settings(
        llm=llm_llama,
        llm_config = {
            "model_list": [
                {
                    "model_name": llm_llama,
                    "litellm_params": {
                        "model": llm_llama,
                        "api_base": "http://127.0.0.1:8080/v1",
                        "api_key": "sk-no-key-required",
                        "temperature": 0.1,
                        "frequency_penalty": 1.5,
                        "max_tokens": 512,
                    },
                }
            ],
            "rate_limit": {
                llm_llama: "30000 per 1 minute",
            },
        },
        summary_llm=llm_llama,
        summary_llm_config={
            "rate_limit": {
                llm_llama: "30000 per 1 minute",
            },
        },
        embedding="text-embedding-3-small",
        embedding_config={},
        temperature=0.1,
        batch_size=1,
        verbosity=1,
        paper_directory=pathlib.Path.cwd().joinpath("litqa_pdfs"),
        index_directory=pathlib.Path.cwd().joinpath("litqa_pdfs/index"),
        answer=AnswerSettings(
            evidence_k=5,
            evidence_detailed_citations=True,
            evidence_retrieval=True,
            evidence_summary_length="about 100 words",
            evidence_skip_summary=False,
            answer_max_sources=5,
            max_answer_attempts=None,
            answer_length="about 200 words, but can be longer",
            max_concurrent_requests=10,
        ),
        parsing=ParsingSettings(
            chunk_size=5000,
            overlap=250,
            citation_prompt=citation_prompt,
            structured_citation_prompt=structured_citation_prompt,
        ),
        prompts=PromptSettings(
            summary=summary_prompt,
            qa=qa_prompt,
            select=select_paper_prompt,
            pre=None,
            post=None,
            system=default_system_prompt,
            use_json=True,
            summary_json=summary_json_prompt,
            summary_json_system=summary_json_system_prompt,
            context_outer=CONTEXT_OUTER_PROMPT,
            context_inner=CONTEXT_INNER_PROMPT,
        ),
        agent=AgentSettings(
            agent_llm=llm_llama,
            agent_llm_config={
                "model_list": [
                    {
                        "model_name": llm_llama,
                        "litellm_params": {
                            "model": llm_llama,
                        },
                    }
                ],
                "rate_limit": {
                    llm_llama: "30000 per 1 minute",
                },
            },
            agent_prompt=env_reset_prompt,
            agent_system_prompt=env_system_prompt,
            search_count=8,
            index=IndexSettings(
                paper_directory=pathlib.Path.cwd().joinpath("litqa_pdfs"),
                index_directory=pathlib.Path.cwd().joinpath("litqa_pdfs/index"),
            ),
        ),
    )

    # Load the LitQA v2 dataset (eval split)
    dataset = TaskDataset.from_name(TASK_DATASET_NAME, settings=settings)

    records = []
    for i in range(len(dataset)):
        env = dataset.get_new_env_by_idx(i)
        q = env._query

        record = {
            "id": str(q.question_id) if isinstance(q.question_id, UUID) else q.question_id,
            "question": q.question,
            "options": q.options,
            "correct_answer": q.ideal_answer,
            "sources": env.sources,
        }
        records.append(record)

    with open("data/litqa_eval_repro_llama.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(records)} questions to litqa_eval_repro_llama.json")

    response = ask("Which of the following proteins has the greatest reduction in association with mutant drosophila SMN D20V protein vs. WT SMN?", settings=settings)

    asyncio.run(evaluate(dataset))

async def evaluate(dataset):
    metrics_callback = MeanMetricsCallback(eval_dataset=dataset)
    evaluator = Evaluator(
        config=EvaluatorConfig(batch_size=3),
        agent=SimpleAgent(),
        dataset=dataset,
        callbacks=[metrics_callback],
    )
    await evaluator.evaluate()

    # Save result to JSON file
    with open("results/llama_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(metrics_callback.eval_means, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    asyncio.run(main())


