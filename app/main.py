from fastapi import FastAPI

app = FastAPI(title="AI Feature Testing Lab")

@app.get("/health")
def health():
    return {"status": "healthy"}