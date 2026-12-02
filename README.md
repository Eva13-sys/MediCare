# 🏥 MediCare AI Platform

A **multi-agent AI healthcare system** that enables medical question answering, document retrieval, summarization, and intelligent advisory using LLMs and vector search.

---

## Live Demo

 http://3.82.48.175/

---

## 🧠 Features

* 🔹 **Conversational RAG Agent** (context-aware medical chatbot)
* 🔹 **Document QA Agent** (stateless retrieval API)
* 🔹 **Medical Summarization Agent**
* 🔹 **Confidence & Validation Agent**
* 🔹 **Symptom-based Advisory Agent**
* 🔹 **Real-time Metrics & Latency Tracking**

---

## Architecture

* LLM: **LLaMA 3 (via Groq)**
* Retrieval: **Pinecone Vector DB**
* Framework: **LangChain**
* Backend: **Flask**
* Deployment: **Docker + Render** (AWS EC2 workflow is available manually)

---

## API Endpoints

### Health Check

```
GET /health
```

### Metrics

```
GET /metrics
```

### RAG Chat

```
POST /get
Body: msg=your_query
```

### Document QA

```
POST /ask-doc
Body: { "query": "..." }
```

### Summarization

```
POST /summarize
Body: { "text": "..." }
```

### Validation

```
POST /validate
Body: { "answer": "..." }
```

### Advice

```
POST /advice
Body: { "symptoms": "..." }
```

---

## 📊 Metrics Example

```json
{
  "total_requests": 0,
  "measured_requests": 0,
  "avg_latency_ms": 0.0,
  "p50_latency_ms": 0.0,
  "p95_latency_ms": 0.0
}
```

Run a repeatable 10-request `/get` benchmark with:

```bash
python benchmark_metrics.py --url http://127.0.0.1:8080 --runs 10
```

Local benchmark sample (10 requests): average `1119.07 ms`, p50
`1069.81 ms`, p95 `1887.27 ms`, with a range of `681.44-1887.27 ms`.

---

## 🛠️ Local Setup

```bash
git clone https://github.com/Eva13-sys/MediCare
cd MediCare

conda create -n medicare python=3.10 -y
conda activate medicare

pip install -r requirements.txt
```

### Create `.env`

```
PINECONE_API_KEY=your_key
GROQ_API_KEY=your_key
PINECONE_HOST=your_host
```

### Index Data

```

python store_index.py
```

### Run App

```
python app.py
```

---

## 🐳 Docker Run

```bash
docker build -t medicare .
docker run -d -p 80:8080 --env-file .env medicare
```

---

## ☁️ Deploy on Render

1. Push the project to the `main` branch on GitHub.
2. In Render, choose **New > Web Service** and connect this repository.
3. Select the `main` branch and use the repository's Dockerfile.
4. Add these environment variables in the Render service settings:
   - `PINECONE_API_KEY`
   - `PINECONE_HOST`
   - `GROQ_API_KEY`
5. Set the health check path to `/health`, then deploy.

The service uses Render's `PORT` environment variable. Free web services spin down after 15 minutes without traffic and may take about a minute to start again.
Embeddings use FastEmbed's ONNX runtime with the same 384-dimensional model used by the existing Pinecone index to reduce memory use.

## Optional Deployment (AWS EC2)

* Dockerized application deployed on EC2
* Exposed via public IP
* Environment variables managed via GitHub Actions secrets
* Supports real-time metrics monitoring

---

## 🧠 Key Highlights

* Built **5 production-ready AI agents**
* Implemented **RAG with memory and citations**
* Added **latency tracking and observability**
* Designed **modular multi-agent architecture**

---

## 📌 Tech Stack

* Python
* Flask
* LangChain
* Pinecone
* Groq (LLaMA 3)
* Docker
* AWS EC2

---

## 📄 License

Apache-2.0

<!-- # MediCare

# How to run?
### STEPS:

Clone the repository

```bash
git clone https://github.com/Eva13-sys/MediCare
```
### STEP 01- Create a conda environment after opening the repository

```bash
conda create -n medicare python=3.10 -y
```

```bash
conda activate medicare
```


### STEP 02- install the requirements
```bash
pip install -r requirements.txt
```


### Create a `.env` file in the root directory and add your Pinecone & openai credentials as follows:

```ini
PINECONE_API_KEY = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
OPENAI_API_KEY = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```


```bash
# run the following command to store embeddings to pinecone
python store_index.py
```

```bash
# Finally run the following command
python app.py
```

Now,
```bash
open up localhost:
```


### Techstack Used:

- Python
- LangChain
- Flask
- GPT
- Pinecone



# AWS-CICD-Deployment-with-Github-Actions

## 1. Login to AWS console.

## 2. Create IAM user for deployment

	#with specific access

	1. EC2 access : It is virtual machine

	2. ECR: Elastic Container registry to save your docker image in aws


	#Description: About the deployment

	1. Build docker image of the source code

	2. Push your docker image to ECR

	3. Launch Your EC2 

	4. Pull Your image from ECR in EC2

	5. Lauch your docker image in EC2

	#Policy:

	1. AmazonEC2ContainerRegistryFullAccess

	2. AmazonEC2FullAccess

	
## 3. Create ECR repo to store/save docker image
    - Save the URI: 278833446557.dkr.ecr.us-east-1.amazonaws.com/medicare

	
## 4. Create EC2 machine (Ubuntu) 

## 5. Open EC2 and Install docker in EC2 Machine:
	
	
	#optinal

	sudo apt-get update -y

	sudo apt-get upgrade
	
	#required

	curl -fsSL https://get.docker.com -o get-docker.sh

	sudo sh get-docker.sh

	sudo usermod -aG docker ubuntu

	newgrp docker
	
# 6. Configure EC2 as self-hosted runner:
    setting>actions>runner>new self hosted runner> choose os> then run command one by one


# 7. Setup github secrets:

   - AWS_ACCESS_KEY_ID
   - AWS_SECRET_ACCESS_KEY
   - AWS_DEFAULT_REGION
   - ECR_REPO
   - PINECONE_API_KEY
   - OPENAI_API_KEY -->

