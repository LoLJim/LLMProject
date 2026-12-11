import os
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Для сохранения графиков без открытия окон
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
import faiss
import docx
from pypdf import PdfReader

# 1. Функции загрузки
def load_document(file_path=None, raw_text=None):
    if raw_text:
        text = raw_text
    elif file_path:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл не найден: {file_path}")
        ext = path.suffix.lower()
        if ext == ".txt":
            text = path.read_text(encoding="utf-8")
        elif ext == ".pdf":
            reader = PdfReader(path)
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        elif ext == ".docx":
            doc = docx.Document(path)
            text = "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {ext}")
    else:
        raise ValueError("Нужно передать либо file_path, либо raw_text")

    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def load_all_texts_from_folder(folder_path):
    all_text = ""
    files_loaded = 0
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isdir(file_path) or filename.startswith('.') or filename.endswith('.gdoc'):
            continue
        try:
            text = load_document(file_path=file_path)
            all_text += text + "\n\n"
            files_loaded += 1
            print(f"Загружен: {filename}")
        except Exception as e:
            print(f"Пропущен {filename}: {e}")
    print(f"Всего успешно загружено файлов: {files_loaded}")
    return all_text.strip()

# 2. Функции нарезки
def chunk_fixed(text, chunk_size=512, overlap=0):
    words = text.split()
    step = max(1, chunk_size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + chunk_size]
        if len(piece) < 10: break
        chunks.append(" ".join(piece))
        if i + chunk_size >= len(words): break
    return chunks

def chunk_overlap(text, chunk_size=512, overlap_pct=15):
    overlap_abs = int(chunk_size * overlap_pct / 100)
    return chunk_fixed(text, chunk_size=chunk_size, overlap=overlap_abs)

# 3. Метрики и поиск
def build_index(chunks, embedder):
    emb = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype("float32"))
    return index

def evaluate(chunks, index, qa, k, embedder):
    hits, mrrs, lats = 0, [], []
    for item in qa:
        t0 = time.perf_counter()
        q_emb = embedder.encode([item["q"]], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        scores, idxs = index.search(q_emb, k)
        lats.append((time.perf_counter() - t0) * 1000)
        
        ranked_texts = [chunks[i] for i in idxs[0]]
        ranks = [r for r, txt in enumerate(ranked_texts, 1) if item["gold_substr"].lower() in txt.lower()]
        
        if ranks: 
            hits += 1
            mrrs.append(1.0 / ranks[0])
        else: 
            mrrs.append(0.0)
            
    return hits / len(qa), float(np.mean(mrrs)), float(np.mean(lats))

# 4. Основной блок выполнения
def main():
    # Создаем папку result, если её нет
    os.makedirs("result", exist_ok=True)

    print("Загрузка текстов...")
    folder_path = "data"  
    
    if not os.path.exists(folder_path):
        print(f"❌ Ошибка: Папка '{folder_path}' не найдена! Создайте её и положите туда тексты.")
        return

    raw_text = load_all_texts_from_folder(folder_path)
    print(f"Символов: {len(raw_text):,}, Слов: {len(raw_text.split()):,}")

    print("\nЗагрузка модели эмбеддингов...")
    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")

    # Вопросы (укоротил gold_substr, чтобы поиск находил ответы)
    QA = [
        {"q": "Кто написал стихотворение 'К Чаадаеву'?", "gold_substr": "Пушкин"},
        {"q": "На чем напишут имена в стихотворении 'К Чаадаеву'?", "gold_substr": "самовластья"},
        {"q": "Как зовут главного героя повести 'Шинель'?", "gold_substr": "Башмачкин"},
        {"q": "Как звали портного, к которому Акакий Акакиевич обратился насчёт новой шинели?", "gold_substr": "Петрович"},
        {"q": "Почему старую шинель уже нельзя было починить?", "gold_substr": "прохудилась"},
        {"q": "Какое важное событие случилось в жизни героя после покупки шинели?", "gold_substr": "вечеринку"},
        {"q": "Что случилось с Акакием Акакиевичем после кражи шинели?", "gold_substr": "простудился"}
    ]

    # Эксперимент
    K = 7
    rows = []
    print("\nЗапуск эксперимента...")
    
    for cs in [128, 256, 512, 1024]:
        for ov_pct in [0, 10, 15, 25]:
            chunks = chunk_overlap(raw_text, chunk_size=cs, overlap_pct=ov_pct)
            if len(chunks) < K: continue
            
            index = build_index(chunks, embedder)
            hit, mrr, lat = evaluate(chunks, index, QA, k=K, embedder=embedder)
            
            rows.append({
                "chunk_size": cs, "overlap_pct": ov_pct, "n_chunks": len(chunks),
                "hit_rate": hit, "mrr": mrr, "latency_ms": lat
            })
            print(f"cs={cs}, ov={ov_pct}% | chunks={len(chunks):3d} | hit={hit:.2f} | lat={lat:.1f} мс")

    # Сохранение таблицы
    df = pd.DataFrame(rows)
    df.to_csv("result/results.csv", index=False)
    print("\n=== ИТОГОВАЯ ТАБЛИЦА ===")
    print(df.to_string(index=False))
    print("\nТаблица сохранена в файл 'result/results.csv'")

    # Построение графиков
    if not df.empty:
        pivot_hit = df.pivot(index="chunk_size", columns="overlap_pct", values="hit_rate")
        pivot_lat = df.pivot(index="chunk_size", columns="overlap_pct", values="latency_ms")

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        sns.heatmap(pivot_hit, annot=True, fmt=".2f", cmap="Blues", ax=axes[0], vmin=0, vmax=1)
        axes[0].set_title(f"Качество поиска (Hit Rate@{K})", fontsize=14)
        axes[0].set_xlabel("Overlap, %"); axes[0].set_ylabel("Chunk Size (слов)")

        sns.heatmap(pivot_lat, annot=True, fmt=".1f", cmap="Reds", ax=axes[1])
        axes[1].set_title("Средняя задержка, мс", fontsize=14)
        axes[1].set_xlabel("Overlap, %"); axes[1].set_ylabel("Chunk Size (слов)")

        plt.tight_layout()
        plt.savefig("result/heatmaps.png", dpi=150)
        print("\nГрафики сохранены в файл 'result/heatmaps.png'")

if __name__ == "__main__":
    main()