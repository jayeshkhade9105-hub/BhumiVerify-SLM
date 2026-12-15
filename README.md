# BhumiVerify-SLM
---
base_model: Qwen/Qwen3-4B-Base
library_name: peft
license: apache-2.0
language:
  - en
  - mr
tags:
  - legal-nlp
  - indian-land-records
  - real-estate-law
  - structured-output
  - json
  - qwen3
  - lora
  - adaption
datasets:
  - indian_land_title_audit
pipeline_tag: text-generation
---

# BhumiVerify-SLM

**BhumiVerify-SLM** is a domain-adapted, bilingual (English + Marathi) Small Language Model (`Qwen/Qwen3-4B-Base` fine-tuned with LoRA via Adaption's AutoScientist) built to audit Indian land records—including **7/12 extracts (Satbara Utara)**, **Ferfar mutation entries**, and **property sale deeds**—and output strict JSON title-risk assessments.

Built by **Jayesh Khade** for the **Adaptive Intelligence Challenge** (Adaption × HackCulture).

---

## Model Links & Repositories

* **Hugging Face Model:** [Jayesh9105/BhumiVerify-SLM](https://huggingface.co/Jayesh9105/BhumiVerify-SLM)
* **Kaggle Model:** [jayeshkhade/bhumiverify-slm](https://www.kaggle.com/models/jayeshkhade/bhumiverify-slm)
* **GitHub Repository:** [jayeshkhade9105-hub/BhumiVerify-SLM](https://github.com/jayeshkhade9105-hub/BhumiVerify-SLM)

---

## Model Details

* **Developed by:** Jayesh Khade
* **Model Type:** Causal Language Model with LoRA Adapter (`PEFT 0.15.1`, `Safetensors`)
* **Base Model:** `Qwen/Qwen3-4B-Base` (4B parameters)
* **Training Run ID:** `adaption_qwen3_4b_base_indian_land_title_audit_7f9e6870`
* **Languages:** English (`en`), Marathi (`mr`)
* **License:** Apache 2.0

---

## Intended Use

### Direct Use
Auditing revenue extracts, mutation notes, and deed clauses to flag property title defects and generate structured legal risk summaries:
* **Input:** A clause or excerpt from a 7/12 extract, Ferfar mutation entry, or sale deed.
* **Output:** A strict JSON object containing:
  * `risk_level`: `"HIGH"`, `"MEDIUM"`, or `"LOW"`
  * `defect_type`: Standardized legal defect category (e.g., `UNCERTIFIED_MUTATION`, `RESTRICTED_TENURE`, `MISSING_HEIR_CONSENT`, `ACTIVE_ENCUMBRANCE`, `CLEAN_TITLE`)
  * `flagged_terms`: List of specific legal phrases or entries triggering the risk
  * `audit_summary`: Plain-English explanation of the defect and recommended verification steps

### Out-of-Scope Use
BhumiVerify-SLM is a decision-support and pre-audit tool for document screening. It is not a substitute for formal legal due diligence or title certification by a registered Indian property advocate.

---

## Bias, Risks, and Limitations

* **Class Skew in Seed Data:** The initial 1,000-row seed dataset (`indian_land_title_audit`) contained 87.2% high-risk defect scenarios, which can make the model conservative on borderline clauses unless calibrated with balanced domain expansion.
* **Jurisdictional Scope:** Primarily modeled around Maharashtra revenue terminology (7/12 Satbara Utara, Ferfar, Tehsildar orders, Class-II occupancy) alongside general Indian Transfer of Property Act concepts.
* **Verification Required:** Always cross-check flagged mutation numbers and encumbrances against official state land portals (such as Mahabhulekh) and Sub-Registrar records.

---

## How to Get Started with the Model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "Qwen/Qwen3-4B-Base"
adapter_id = "Jayesh9105/BhumiVerify-SLM"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model = PeftModel.from_pretrained(base_model, adapter_id)

prompt = (
    "Examine this Ferfar entry: Mutation Entry No. 40, Gift Deed registration. "
    "Remark: Challenged by other heirs alleging Undue Influence; Tehsildar marked "
    "the entry as 'Stayed pending Civil Court Order'. Evaluate the reliability of "
    "the current holder status and output JSON."
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.1)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
