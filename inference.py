import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen3-4B-Base"
ADAPTER_ID = "Jayesh9105/BhumiVerify-SLM"


def load_bhumiverify():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
    model.eval()
    return tokenizer, model


def audit_land_record(tokenizer, model, record_text: str) -> str:
    prompt = (
        "Audit the following Indian land record excerpt and return a strict JSON "
        "risk assessment with keys risk_level, defect_type, flagged_terms, and "
        f"audit_summary:\n\n{record_text}"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.1,
            do_sample=False,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response.strip()


if __name__ == "__main__":
    sample_records = [
        (
            "7/12 Extract (Satbara Utara) - Survey No. 42/2: Current occupant recorded "
            "under Class-II Occupancy (Occupancy Class-II / New Tenure) granted for "
            "agricultural rehabilitation. Sale deed executed without prior Collector "
            "permission or Nazarana payment."
        ),
        (
            "Ferfar Mutation Entry No. 118: Mutation based on registered Sale Deed "
            "dated 14-03-2024. Notice period under Section 150 of Maharashtra Land "
            "Revenue Code completed with zero objections; Circle Officer certified "
            "the entry and no active bank encumbrances appear in Other Rights."
        ),
    ]

    tokenizer, model = load_bhumiverify()
    for idx, record in enumerate(sample_records, start=1):
        print(f"\n--- Sample Audit #{idx} ---")
        print(audit_land_record(tokenizer, model, record))
