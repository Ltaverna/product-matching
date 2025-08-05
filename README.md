# Solución Práctica: Pipeline de Matching de Productos

## Arquitectura Recomendada

**Stack Tecnológico:**
- **Base de Datos:** PostgreSQL + pgvector extension
- **Backend:** Python con FastAPI
- **Embeddings:** OpenAI text-embedding-3-small (costo-efectivo para español)
- **Fuzzy Matching:** RapidFuzz
- **Preprocesamiento:** spaCy + regex custom

**Por qué esta arquitectura:**
- PostgreSQL + pgvector: Unifica datos estructurados y vectores, familiar, escalable hasta 10M+ productos
- OpenAI embeddings: Excelente para español, fácil implementación, costo razonable (~$50-200/mes)
- Híbrido fuzzy + embeddings: Captura tanto errores tipográficos como variaciones semánticas

## Pipeline Completo

### Fase 1: Setup de Base de Datos

```sql
-- Crear extensión pgvector
CREATE EXTENSION vector;

-- Tabla catálogo maestro
CREATE TABLE productos_maestro (
    id SERIAL PRIMARY KEY,
    codigo_producto VARCHAR(50) UNIQUE,
    nombre_producto TEXT,
    nombre_normalizado TEXT,
    embedding vector(1536),
    categoria VARCHAR(100),
    created_at TIMESTAMP DEFAULT NOW()
);

-- Tabla productos proveedores
CREATE TABLE productos_proveedor (
    id SERIAL PRIMARY KEY,
    codigo_proveedor VARCHAR(50),
    nombre_producto TEXT,
    nombre_normalizado TEXT,
    precio_costo DECIMAL(10,2),
    embedding vector(1536),
    producto_maestro_id INTEGER REFERENCES productos_maestro(id),
    confidence_score DECIMAL(5,4),
    metodo_match VARCHAR(20), -- 'embedding', 'fuzzy', 'hybrid'
    needs_review BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Índices para performance
CREATE INDEX ON productos_maestro USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX ON productos_proveedor USING ivfflat (embedding vector_cosine_ops);
CREATE INDEX ON productos_maestro(nombre_normalizado);
CREATE INDEX ON productos_proveedor(nombre_normalizado);
```

### Fase 2: Preprocesamiento de Texto

```python
import re
import unicodedata
from typing import str

class ProductNameProcessor:
    def __init__(self):
        # Patrones comunes en nombres de productos
        self.unit_patterns = {
            r'\b(\d+)\s*(mts?|metros?)\b': r'\1 metros',
            r'\b(\d+)\s*(cms?|centimetros?)\b': r'\1 cm',
            r'\b(\d+)\s*(mms?|milimetros?)\b': r'\1 mm',
            r'\b(\d+)\s*(kgs?|kilogramos?)\b': r'\1 kg',
            r'\b(\d+)\s*(grs?|gramos?)\b': r'\1 gr',
            r'\b(\d+)\s*(lts?|litros?)\b': r'\1 litros',
        }
        
        self.brand_patterns = {
            '3m': '3M',
            'gpt': 'GPT',
        }
    
    def normalize(self, text: str) -> str:
        if not text:
            return ""
        
        # 1. Lowercase y quitar acentos
        text = text.lower()
        text = unicodedata.normalize('NFD', text)
        text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
        
        # 2. Normalizar unidades de medida
        for pattern, replacement in self.unit_patterns.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        # 3. Normalizar marcas conocidas
        for brand, normalized in self.brand_patterns.items():
            text = re.sub(rf'\b{brand}\b', normalized, text, flags=re.IGNORECASE)
        
        # 4. Limpiar espacios y caracteres especiales
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
```

### Fase 3: Sistema de Embeddings

```python
import openai
import numpy as np
from typing import List, Optional

class EmbeddingGenerator:
    def __init__(self, api_key: str):
        self.client = openai.OpenAI(api_key=api_key)
        self.model = "text-embedding-3-small"  # Costo-efectivo
    
    def generate_embedding(self, text: str) -> List[float]:
        """Genera embedding para un texto"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding
    
    def generate_batch_embeddings(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Genera embeddings en batch para mejor performance"""
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
        return embeddings
```

### Fase 4: Motor de Matching Híbrido

```python
import psycopg2
from rapidfuzz import fuzz, process
import numpy as np
from typing import List, Tuple, Dict

class ProductMatcher:
    def __init__(self, db_connection, embedding_generator, name_processor):
        self.db = db_connection
        self.embedder = embedding_generator
        self.processor = name_processor
    
    def find_matches(self, producto_proveedor: str) -> List[Dict]:
        """
        Pipeline de matching híbrido:
        1. Fuzzy matching rápido para filtrar candidatos
        2. Embedding similarity para ranking final
        """
        # Normalizar input
        nombre_normalizado = self.processor.normalize(producto_proveedor)
        
        # Fase 1: Fuzzy matching para filtrar candidatos (rápido)
        candidatos_fuzzy = self._fuzzy_filter(nombre_normalizado, limit=50)
        
        if not candidatos_fuzzy:
            return []
        
        # Fase 2: Embedding similarity para ranking preciso
        matches = self._embedding_ranking(producto_proveedor, candidatos_fuzzy)
        
        return matches
    
    def _fuzzy_filter(self, nombre_normalizado: str, limit: int = 50) -> List[Tuple]:
        """Filtro rápido con fuzzy matching"""
        cursor = self.db.cursor()
        
        # Obtener todos los nombres normalizados del catálogo maestro
        cursor.execute("""
            SELECT id, codigo_producto, nombre_producto, nombre_normalizado 
            FROM productos_maestro
        """)
        productos_maestro = cursor.fetchall()
        
        # Usar rapidfuzz para encontrar mejores matches
        nombres_maestro = [(p[3], p) for p in productos_maestro]  # (nombre_normalizado, producto_completo)
        
        matches = process.extract(
            nombre_normalizado, 
            nombres_maestro, 
            scorer=fuzz.token_sort_ratio,
            limit=limit,
            score_cutoff=60  # Filtrar matches muy pobres
        )
        
        return [match[0][1] for match in matches]  # Extraer datos del producto
    
    def _embedding_ranking(self, texto_original: str, candidatos: List[Tuple]) -> List[Dict]:
        """Ranking final usando embeddings"""
        if not candidatos:
            return []
        
        # Generar embedding del producto de proveedor
        embedding_proveedor = self.embedder.generate_embedding(texto_original)
        
        resultados = []
        for candidato in candidatos:
            id_maestro, codigo, nombre_maestro, nombre_norm = candidato
            
            # Obtener embedding del producto maestro (o generarlo si no existe)
            embedding_maestro = self._get_or_create_embedding(id_maestro, nombre_maestro)
            
            # Calcular similaridad coseno
            similarity = np.dot(embedding_proveedor, embedding_maestro) / (
                np.linalg.norm(embedding_proveedor) * np.linalg.norm(embedding_maestro)
            )
            
            # Calcular fuzzy score adicional
            fuzzy_score = fuzz.token_sort_ratio(texto_original.lower(), nombre_maestro.lower()) / 100
            
            # Score híbrido (puede ajustarse según performance)
            hybrid_score = 0.7 * similarity + 0.3 * fuzzy_score
            
            resultados.append({
                'id_maestro': id_maestro,
                'codigo_maestro': codigo,
                'nombre_maestro': nombre_maestro,
                'similarity_score': float(similarity),
                'fuzzy_score': fuzzy_score,
                'hybrid_score': float(hybrid_score),
                'metodo': 'hybrid'
            })
        
        # Ordenar por score híbrido descendente
        resultados.sort(key=lambda x: x['hybrid_score'], reverse=True)
        return resultados[:10]  # Top 10 matches
    
    def _get_or_create_embedding(self, id_maestro: int, nombre_maestro: str) -> List[float]:
        """Obtiene embedding existente o lo genera"""
        cursor = self.db.cursor()
        cursor.execute("SELECT embedding FROM productos_maestro WHERE id = %s", (id_maestro,))
        result = cursor.fetchone()
        
        if result and result[0]:
            return result[0]  # Ya existe embedding
        else:
            # Generar y guardar embedding
            embedding = self.embedder.generate_embedding(nombre_maestro)
            cursor.execute(
                "UPDATE productos_maestro SET embedding = %s WHERE id = %s",
                (embedding, id_maestro)
            )
            self.db.commit()
            return embedding
```

### Fase 5: API y Procesamiento Automático

```python
from fastapi import FastAPI, UploadFile, File
import pandas as pd
import io

app = FastAPI()

# Inicializar componentes
processor = ProductNameProcessor()
embedder = EmbeddingGenerator(api_key="tu-openai-key")
matcher = ProductMatcher(db_connection, embedder, processor)

@app.post("/match-products/")
async def match_products(file: UploadFile = File(...)):
    """Procesa archivo Excel de productos de proveedor"""
    
    # Leer Excel
    content = await file.read()
    df = pd.read_excel(io.BytesIO(content))
    
    resultados = []
    
    for index, row in df.iterrows():
        codigo_proveedor = row['COD. PROV.']
        nombre_producto = row['NOMBRE DEL PRODUCTO']
        precio_costo = row['P. COSTO s/I']
        
        # Buscar matches
        matches = matcher.find_matches(nombre_producto)
        
        if matches:
            mejor_match = matches[0]
            
            # Determinar si necesita revisión manual
            needs_review = mejor_match['hybrid_score'] < 0.85
            
            # Guardar en BD
            save_match_result(
                codigo_proveedor, 
                nombre_producto, 
                precio_costo,
                mejor_match,
                needs_review
            )
            
            resultados.append({
                'codigo_proveedor': codigo_proveedor,
                'nombre_original': nombre_producto,
                'mejor_match': mejor_match,
                'needs_review': needs_review
            })
    
    return {"procesados": len(resultados), "resultados": resultados}

def save_match_result(codigo_prov, nombre_prod, precio, match, needs_review):
    """Guarda resultado del matching en BD"""
    cursor = db.cursor()
    
    # Normalizar nombre
    nombre_norm = processor.normalize(nombre_prod)
    
    # Generar embedding
    embedding = embedder.generate_embedding(nombre_prod)
    
    cursor.execute("""
        INSERT INTO productos_proveedor 
        (codigo_proveedor, nombre_producto, nombre_normalizado, precio_costo, 
         embedding, producto_maestro_id, confidence_score, metodo_match, needs_review)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        codigo_prov, nombre_prod, nombre_norm, precio,
        embedding, match['id_maestro'], match['hybrid_score'],
        match['metodo'], needs_review
    ))
    
    db.commit()
```

## Plan de Implementación por Fases

### Semana 1-2: Setup Base
1. Configurar PostgreSQL + pgvector
2. Crear tablas y cargar catálogo maestro
3. Implementar preprocesamiento básico
4. Generar embeddings del catálogo maestro (batch nocturno)

### Semana 3-4: Motor de Matching
1. Implementar fuzzy matching con RapidFuzz
2. Integrar embeddings de OpenAI
3. Desarrollar scoring híbrido
4. Testing con muestra pequeña (1000 productos)

### Semana 5-6: Automatización
1. Crear API FastAPI
2. Interface de carga de Excel
3. Dashboard básico para revisión manual
4. Procesamiento batch automático

### Semana 7-8: Optimización
1. Tuning de umbrales de confidence
2. Mejoras en preprocesamiento específico
3. Monitoreo y métricas
4. Deploy en producción

## Costos Estimados Mensuales

- **OpenAI Embeddings:** ~$150/mes (100k productos + actualizaciones)
- **PostgreSQL Cloud:** ~$200/mes (instancia optimizada)
- **Servidor aplicación:** ~$100/mes
- **Total:** ~$450/mes

## KPIs de Éxito

- **Precisión objetivo:** >90% para scores >0.85
- **Velocidad:** <100ms por matching individual
- **Cobertura:** >95% de productos con match sugerido
- **Revisión manual:** <15% de matches requieren intervención

Esta solución te da un sistema escalable que puedes implementar gradualmente y ajustar según tus resultados reales.
