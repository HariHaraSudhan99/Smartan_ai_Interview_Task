import json
from infer import predict
from llm import ollama_chat

SYSTEM_PROMPT = """You are an assistant that explains the result of a human action classification.
Rules:
- Use ONLY the provided classifier outputs (labels + probabilities).
- If confidence is low, explain why the confidence is low and and give at most 2 feedbacks on ways the user can improve the video quality, framing or posturing.
- Do NOT invent events, objects, people, or scenes not present in the outputs.
- Provide a concise, practical interpretation.
"""

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ollama_model", default="gemma3:4b")
    ap.add_argument("--ckpt", default="x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--task", default="Explain the prediction and suggest next steps.")
    args = ap.parse_args()

    # 1) X3D prediction
    pred = predict(video_path=args.video, ckpt_path=args.ckpt, topk=args.topk)
    pred_json = json.dumps(pred, indent=2)

    # 2) LLM reasoning grounded on prediction JSON
    user_prompt = f"""Video classifier output (JSON):
{pred_json}

User request:
{args.task}

Output format:
- Predicted label + confidence
- What the user likely did in the video to get this prediction.
- Any funny or interesting observations about the prediction.
- 2 specific, actionable feedback points for the user to improve to get a better prediction next time.
"""
    answer = ollama_chat(
        model=args.ollama_model,
        system=SYSTEM_PROMPT,
        user=user_prompt,
        temperature=0.2,
    )

    print("=== X3D Prediction ===")
    print(pred_json)
    print("\n=== LLM Response ===")
    print(answer)

if __name__ == "__main__":
    main()