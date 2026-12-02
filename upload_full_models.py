from huggingface_hub import HfApi

api = HfApi()
user = api.whoami()["name"]

for seed in [42, 43, 44]:
    repo_id = f"{user}/finbert-full-ft-seed{seed}"
    api.create_repo(repo_id, private=False, exist_ok=True)
    api.upload_folder(folder_path=f"runs/full_seed{seed}/model", repo_id=repo_id)
    print("Uploaded:", f"https://huggingface.co/{repo_id}")