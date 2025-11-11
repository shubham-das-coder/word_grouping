import json
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("sanganaka/hin2kan_model")
model = AutoModelForSeq2SeqLM.from_pretrained("sanganaka/hin2kan_model")

# Path to your dataset file
file_path = "/home/shubhamdas-pg/nllb-finetuning/datasets/hindi-kannada/hi_kn_ungrouped_test.jsonl"  # change this if needed

# Output file path (only Kannada translations)
output_file = "kannada_only.txt"

# Read first 20 Hindi sentences
hin_sentences = []
with open(file_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 20:
            break
        data = json.loads(line.strip())
        hin_sentences.append(data["translation"]["hin"])

# Open file to save Kannada translations
with open(output_file, "w", encoding="utf-8") as out:
    for idx, article in enumerate(hin_sentences, 1):
        inputs = tokenizer(article, return_tensors="pt")

        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("kan_Knda"),
            max_length=50
        )

        translation = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

        # Print for checking
        print(f"{idx}. Hindi: {article}")
        print(f"Kannada: {translation}")
        print("--------------------------------------------------")

        # Save only Kannada line
        out.write(translation + "\n")

print(f"\nOnly Kannada translations saved to: {output_file}")
