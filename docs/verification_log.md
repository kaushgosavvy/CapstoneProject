GET /, /health, /info -> 200 OK
Invalid body (items=0) -> 422 OK
Row 0: eta_diff=0.00e+00, cancel_prob_diff=0.00e+00
Row 1: eta_diff=0.00e+00, cancel_prob_diff=0.00e+00
Row 2: eta_diff=0.00e+00, cancel_prob_diff=8.67e-18
Row 3: eta_diff=0.00e+00, cancel_prob_diff=0.00e+00
Row 4: eta_diff=0.00e+00, cancel_prob_diff=3.33e-16
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 1696.98it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 2619.54it/s]
Support valid -> 200 answered | Injection -> 200 refused OK
ALL API CHECKS PASSED


## Part E Task 2 — Packaging & Container Verification

- `requirements.txt` (pinned versions with `--extra-index-url https://download.pytorch.org/whl/cpu`), `.gitignore`, `.dockerignore`, and `Dockerfile` (slim Python base matching `projenv`, `WORKDIR /app`, `requirements.txt` copied and installed before application code, `uvicorn app.main:app --host 0.0.0.0 --port 8000`) created and verified.

(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> docker build -t zomato-intelligence-api .
[+] Building 299.6s (10/10) FINISHED                                                                                                                                                                  docker:desktop-linux
 => [internal] load build definition from Dockerfile                                                                                                                                                                  0.0s
 => => transferring dockerfile: 256B                                                                                                                                                                                  0.0s
 => [internal] load metadata for docker.io/library/python:3.12-slim                                                                                                                                                   1.9s
 => [internal] load .dockerignore                                                                                                                                                                                     0.0s
 => => transferring context: 182B                                                                                                                                                                                     0.0s
 => [1/5] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                                                                                             2.1s
 => => resolve docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                                                                                             0.0s
 => => sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712 12.12MB / 12.12MB                                                                                                                      0.9s
 => => sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233 248B / 248B                                                                                                                            0.6s
 => => sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6 1.29MB / 1.29MB                                                                                                                        0.9s
 => => extracting sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6                                                                                                                             0.2s
 => => extracting sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712                                                                                                                             0.8s
 => => extracting sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233                                                                                                                             0.0s
 => [internal] load build context                                                                                                                                                                                     0.0s
 => => transferring context: 2.99kB                                                                                                                                                                                   0.0s
 => [2/5] WORKDIR /app                                                                                                                                                                                                0.1s
 => [3/5] COPY requirements.txt .                                                                                                                                                                                     0.1s
 => [4/5] RUN pip install --no-cache-dir -r requirements.txt                                                                                                                                                        182.1s
 => [5/5] COPY . .                                                                                                                                                                                                    0.7s
 => exporting to image                                                                                                                                                                                              112.3s
 => => exporting layers                                                                                                                                                                                              73.3s
 => => exporting manifest sha256:2b3252b78cce55bc7fa35af8f5db2310b71e95cb9248f803c44787d0a833dbd0                                                                                                                     0.0s
 => => exporting config sha256:cf7d4f9b6700e0c4c8b91ac7cea2e4d97ff4396cc969ab34a267375e455adeb9                                                                                                                       0.0s
 => => exporting attestation manifest sha256:9ae5d98250dbd642da6ceecbf8edcd8ccada0f0d5fa8e772d6cd818f646cfd30                                                                                                         0.1s
 => => exporting manifest list sha256:0349abac2d8984ae8e243b0cd99333be61f4d77d94530a0a5719a02afc96b92b                                                                                                                0.0s
 => => naming to docker.io/library/zomato-intelligence-api:latest                                                                                                                                                     0.0s
 => => unpacking to docker.io/library/zomato-intelligence-api:latest                                                                                                                                                 38.8s
(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> docker run -d --name zomato-api -p 8000:8000 zomato-intelligence-api
9f4fbf52725351ce3a91dbfc45e269ca6608a7446924f74164d8c5b3ee9d5e6c
(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> Start-Sleep -Seconds 5
(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> Invoke-RestMethod -Uri http://localhost:8000/health

status
------
ok    


## Part E Task 3 — Release Gates Verification
The 5% minority-class share threshold is configurable and can be relaxed for genuine rare-event domains (such as fraud or sub-1% cancellation regimes) where a naturally low positive rate is expected rather than a data-pipeline defect.

(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> python -m mlops.pipeline_gates
[PASS] Data-Quality Gate
  - All checks passed (eta_features=36, cancel_features=31, minority_share=0.0654 >= 0.0500).
[PASS] Model Gate
  - All checks passed (eta_rmse=4.9583, reduction=66.38%, cancel_pr_auc=0.3294 vs 2x_pos_rate=0.1313).
[PASS] Output Gate
  - All checks passed (cancel_labels={0, 1}, eta_min=19.41 > 0, threshold=0.12).
OVERALL RELEASE GATES: PASS
(projenv) PS C:\Users\KaushalGosavi\Desktop\CapstoneProject> python -m mlops.pipeline_gates --min-minority-share 0.10
[FAIL] Data-Quality Gate
  - Minority-class share 0.0654 is below threshold 0.1000
[PASS] Model Gate
  - All checks passed (eta_rmse=4.9583, reduction=66.38%, cancel_pr_auc=0.3294 vs 2x_pos_rate=0.1313).
[PASS] Output Gate
  - All checks passed (cancel_labels={0, 1}, eta_min=19.41 > 0, threshold=0.12).
OVERALL RELEASE GATES: FAIL