from fastapi import FastAPI

app = FastAPI(title="astro-rag", version="0.1.0")


@app.get("/")
async def root():
    return {"message": "astro-rag is running. See /docs for the API."}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# Lets `python main.py` work too, but the canonical way is:
#   uvicorn main:app --reload
# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
