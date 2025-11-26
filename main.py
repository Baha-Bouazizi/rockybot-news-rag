import os
import streamlit as st
import pickle
import time
from transformers import pipeline
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface import HuggingFaceEmbeddings


st.title("📰 RockyBot — Outil d’analyse d’actualités")
st.sidebar.title("Entrez 3 URLs d'articles d'actualité :")


urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i + 1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("🔍 Analyser les URLs")
file_path = "faiss_store_hf.pkl"

main_placeholder = st.empty()


os.environ["HUGGINGFACEHUB_API_TOKEN"] = "You HF APi token "

endpoint = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="conversational",
    temperature=0.3,
    max_new_tokens=250,
    provider="auto"
)

llm = ChatHuggingFace(llm=endpoint)


def get_and_show_details(keywords, vector_index, llm, top_k=5):
    """Trouve les passages exacts contenant les mots-clés et génère une synthèse propre."""

    try:
        retriever = vector_index.as_retriever()
        results = retriever.invoke(" ".join(keywords))
    except:
        results = []

    filtered = []
    for d in results:
        text = d.page_content
        if any(k.lower() in text.lower() for k in keywords):
            filtered.append({"text": text, "metadata": d.metadata})

    if len(filtered) == 0:
        st.warning("❌ Aucun passage trouvé dans les articles pour ces mots-clés.")
        return

    st.subheader("📄 Passages trouvés :")
    for i, item in enumerate(filtered, start=1):
        st.markdown(f"### Passage {i}")
        src = item["metadata"].get("source", "Source inconnue")
        st.caption(f"🔗 Source : {src}")
        st.write(item["text"])

    # 📌 Synthèse via LLM
    combined_context = "\n\n---\n\n".join([it["text"] for it in filtered])

    prompt = f"""
Tu es un assistant qui répond STRICTEMENT à partir du contexte fourni.

CONTEXTE :
{combined_context}

QUESTION :
Donne les détails exacts concernant : {", ".join(keywords)}.
Inclure :
- ce qu’il s’est passé
- quand
- où
- les victimes / personnes impliquées
- les conséquences

⚠️ Ne rien inventer : répondre UNIQUEMENT avec les informations présentes ci-dessus.
"""

    try:
        resp = llm.invoke(prompt)
        answer = resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        st.error(f"Erreur LLM : {e}")
        return

    st.subheader("🧠 Synthèse basée sur les articles :")
    st.write(answer)



if process_url_clicked:
    try:
        loader = UnstructuredURLLoader(urls=urls, mode="single", strategy="auto")
        main_placeholder.text("📥 Chargement des articles...")
        data = loader.load()

        # SPLIT
        text_splitter = RecursiveCharacterTextSplitter(
            separators=['\n\n', '\n', '.', ','],
            chunk_size=1000,
            chunk_overlap=200
        )
        docs = text_splitter.split_documents(data)
        main_placeholder.text("✂️ Découpage en segments...")

        # EMBEDDINGS + FAISS
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        vectorindex_hf = FAISS.from_documents(docs, embeddings)
        main_placeholder.text("📚 Création de l’index FAISS...")

        # SAVE
        with open(file_path, "wb") as f:
            pickle.dump(vectorindex_hf, f)

        main_placeholder.success("✅ Index sauvegardé ! Vous pouvez poser une question.")
    except Exception as e:
        st.error(f"Erreur pendant le traitement : {e}")


query = st.text_input("💬 Posez une question sur les articles :")

def ask_question(query, vector_index, llm):
    retriever = vector_index.as_retriever()
    docs = retriever.invoke(query)
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
Contexte :
{context}

Question :
{query}

Réponds de manière précise et uniquement à partir du contexte.
"""

    resp = llm.invoke(prompt)
    return resp.content if hasattr(resp, "content") else str(resp)

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorindex_hf = pickle.load(f)

        answer = ask_question(query, vectorindex_hf, llm)
        st.subheader("🧠 Réponse :")
        st.write(answer)

        # Boutons spécifiques (exemple M20 / Staffordshire)
        st.divider()
        st.subheader("🔎 Obtenir plus de détails sur un événement :")

        if st.button("📌 Détails : Staffordshire"):
            get_and_show_details(["Staffordshire"], vectorindex_hf, llm)

        if st.button("📌 Détails : M20"):
            get_and_show_details(["M20"], vectorindex_hf, llm)
#Yrawa7 :)