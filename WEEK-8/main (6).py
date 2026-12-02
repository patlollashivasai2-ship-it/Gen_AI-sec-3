import json
import csv
import requests
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"
INPUT_FILE = "golden_set.json"
OUTPUT_FILE = "baseline_results.csv"


def get_llm_answer(question):
    payload = {
        "model": MODEL_NAME,
        "prompt": question,
        "stream": False,
        "options": {"temperature": 0}
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=180)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def calculate_score(answer, expected_keywords):
    answer_lower = answer.lower()
    matched = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    missing = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    score = (len(matched) / len(expected_keywords) * 100) if expected_keywords else 0
    return round(score, 2), matched, missing


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("\n======================================")
    print("WEEK 6 - GOLDEN QUESTION BASELINE")
    print("======================================")
    print("Total Questions:", len(questions))
    print("Model:", MODEL_NAME)
    print("\nBASELINE RUN STARTED")

    results = []
    total_score = 0
    successful = 0

    for index, item in enumerate(questions, start=1):
        print(f"\n--- Question {index}/{len(questions)}: {item['id']} ---")
        print(item["question"])
        try:
            answer = get_llm_answer(item["question"])
            score, matched, missing = calculate_score(answer, item["keywords"])
            status = "PASS" if score >= 60 else "REVIEW"
            successful += 1
            total_score += score
            print("Answer:", answer)
            print("Keyword score:", score, "%")
            print("Matched:", matched)
            print("Missing:", missing)
            print("Status:", status)
            results.append({
                "Question_ID": item["id"], "Question": item["question"],
                "Expected_Answer": item["expected_answer"], "LLM_Answer": answer,
                "Matched_Keywords": ", ".join(matched), "Missing_Keywords": ", ".join(missing),
                "Score": score, "Status": status, "Source": item["source"],
                "Model": MODEL_NAME, "Release": "v0.1"
            })
        except Exception as error:
            print("Request error:", error)
            results.append({
                "Question_ID": item["id"], "Question": item["question"],
                "Expected_Answer": item["expected_answer"], "LLM_Answer": "",
                "Matched_Keywords": "", "Missing_Keywords": ", ".join(item["keywords"]),
                "Score": 0, "Status": "ERROR", "Source": item["source"],
                "Model": MODEL_NAME, "Release": "v0.1"
            })

    columns = ["Question_ID", "Question", "Expected_Answer", "LLM_Answer", "Matched_Keywords",
               "Missing_Keywords", "Score", "Status", "Source", "Model", "Release"]
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    passed = sum(row["Status"] == "PASS" for row in results)
    review = sum(row["Status"] == "REVIEW" for row in results)
    errors = sum(row["Status"] == "ERROR" for row in results)
    average = total_score / successful if successful else 0

    print("\n======================================")
    print("BASELINE EVALUATION SUMMARY")
    print("======================================")
    print("Release Version: v0.1")
    print("Model:", MODEL_NAME)
    print("Total Questions:", len(questions))
    print("Successful Responses:", successful)
    print("Passed Questions:", passed)
    print("Questions for Review:", review)
    print("Failed Requests:", errors)
    print("Average Keyword Coverage:", round(average, 2), "%")
    print("Evaluation Date:", datetime.now())
    print("Results saved to:", OUTPUT_FILE)
    print("\nBASELINE RUN COMPLETED!")
    print("Release v0.1 created successfully.")


if __name__ == "__main__":
    main()
