import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import tempfile
import os

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Asistente Pedagógico", layout="wide")
st.title("🍎 Chatbot Pedagógico")
st.markdown("Sube un PDF y consulta su contenido. Al finalizar, podré crear una secuencia didáctica.")

# --- BARRA LATERAL (Uso de Secretos de Streamlit) ---
# Intentamos obtener la clave desde los secretos de Streamlit
api_key = st.secrets.get("OPENAI_API_KEY")

with st.sidebar:
    st.header("Documentos")
    uploaded_file = st.file_uploader("Sube tu material (PDF)", type="pdf")
    if not api_key:
        st.error("⚠️ No se encontró la API Key en los Secrets de Streamlit.")

# --- PROCESAMIENTO DEL PDF ---
def get_vectorstore(pdf_file, api_key):
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(pdf_file.getbuffer())
        file_path = tf.name
    
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)
    
    embeddings = OpenAIEmbeddings(openai_api_key=api_key)
    vectorstore = FAISS.from_documents(splits, embeddings)
    os.remove(file_path)
    return vectorstore

# --- LÓGICA DE ESTADO ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if uploaded_file and api_key:
    if st.session_state.vectorstore is None:
        with st.spinner("Analizando documento..."):
            st.session_state.vectorstore = get_vectorstore(uploaded_file, api_key)
            st.success("¡Documento listo!")

# --- INTERFAZ DE CHAT ---
if st.session_state.vectorstore:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("¿Qué deseas consultar?"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        llm = ChatOpenAI(model_name="gpt-4o", temperature=0, openai_api_key=api_key)
        
        template = """Responde basándote únicamente en el siguiente contexto. Si no está en el texto, di que no lo sabes.
        Contexto: {context}
        Pregunta: {question}
        Respuesta:"""
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=st.session_state.vectorstore.as_retriever(),
            chain_type_kwargs={"prompt": PromptTemplate.from_template(template)}
        )
        
        raw_response = qa_chain.invoke(prompt)["result"]
        full_ai_response = f"{raw_response}\n\n---\n**¿Deseas armar una secuencia didáctica sobre este tema?**"
        
        with st.chat_message("assistant"):
            st.markdown(full_ai_response)
            if st.button("Generar Secuencia Didáctica"):
                didactic_prompt = f"Basado en este contenido: {raw_response}, crea una secuencia didáctica profesional con Inicio (motivación), Desarrollo (actividades) y Cierre (evaluación)."
                secuencia = llm.invoke(didactic_prompt).content
                st.info(secuencia)
                st.session_state.chat_history.append({"role": "assistant", "content": secuencia})

        st.session_state.chat_history.append({"role": "assistant", "content": full_ai_response})
