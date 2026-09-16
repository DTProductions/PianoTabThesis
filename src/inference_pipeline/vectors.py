from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
import pandas as pd
from sentence_transformers import SentenceTransformer
import copy
from abc import ABC, abstractmethod

class Encoder(ABC):
    @abstractmethod
    def encode(self, data: str|list[str]) -> list[list[float]] | list[float]:
        raise NotImplementedError()

    @abstractmethod
    def get_dimension(self) -> int:
        raise NotImplementedError()

class SentenceTransformersEncoder(Encoder):
    def __init__(self, model_name: str="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, data):
        return self.model.encode(data).tolist()

    def get_dimension(self):
        return self.model.get_embedding_dimension()

class TableVectorStore(ABC):
    @abstractmethod
    def load_table(self, table_data: pd.DataFrame):
        raise NotImplementedError()

    @abstractmethod
    def search_columns(self, query: str, limit: int) -> list[str]:
        '''Fetch all columns that best match the query.

        Args:
            query: The textual query.
            limit: Maximum number of returned results.

        Returns:
            The best matches for the query, ranked in descending order of relevance.'''
        raise NotImplementedError()

    @abstractmethod
    def search_rows(self, query: str, limit: int) -> list[dict]:
        '''Fetch all rows that best match the query.

        Args:
            query: The textual query.
            limit: Maximum number of returned results.

        Returns:
            The best matches for the query, ranked in descending order of relevance.'''
        raise NotImplementedError()

class QdrantTableVectorStore(TableVectorStore):
    def __init__(self, encoder: Encoder, client_url: str=":memory:", row_collection: str="rows", column_collection: str="columns"):
        self.encoder = encoder
        self.qdrant_client = QdrantClient(client_url)
        self.row_collection = row_collection
        self.column_collection = column_collection

    def load_table(self, train_data: pd.DataFrame) -> None:
        '''Loads the table where samples will be taken from'''
        columns = train_data.columns.tolist()
        rows = train_data.to_dict(orient="records") #train_data.values.tolist()

        self._load_rows(rows)
        self._load_columns(columns)

    def _load_rows(self, rows: list[dict]) -> None:
            '''Loads rows into a QDrant collection'''
            # rows are already dicts with column -> value mappings
            payloads = copy.deepcopy(rows)

            formatted_rows = []
            for payload in payloads:
                formatted_row = "|".join(str(cell).strip() for cell in payload.values())
                payload["embedding_text"] = formatted_row
                formatted_rows.append(formatted_row)
    
            embeddings = self.encoder.encode(formatted_rows)
    
            row_points = []
            for i, (payload, embedding) in enumerate(zip(payloads, embeddings)):
                row_point = PointStruct(
                    id=i,
                    vector=embedding,
                    payload=payload
                )
                row_points.append(row_point)
                
            self._reset_collection(self.row_collection)
            self.qdrant_client.upload_points(self.row_collection, row_points)

    def _load_rows_legacy(self, rows) -> None:
        '''Loads rows into a QDrant collection'''
        formatted_rows = []
        for row in rows:
            formatted_row = "|".join(str(cell).strip() for cell in row) #(map(str,row))
            formatted_rows.append(formatted_row)

        row_embeddings = self.encoder.encode(formatted_rows)
        row_embedding_pairs = zip(formatted_rows, row_embeddings)

        row_points = []
        for i, (text, embedding) in enumerate(row_embedding_pairs):
            row_point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    "text": text,
                }
            )
            row_points.append(row_point)
            
        self._reset_collection(self.row_collection)
        self.qdrant_client.upload_points(self.row_collection, row_points)

    def _load_columns(self, columns: list[str]) -> None:
        '''Loads columns into a QDrant collection'''
        formatted_columns = [column.strip() for column in columns]
        embeddings = self.encoder.encode(formatted_columns)
        column_embedding_pairs = zip(formatted_columns, embeddings)

        column_points = []
        for i, (column, embedding) in enumerate(column_embedding_pairs):
            point = PointStruct(
                id=i,
                vector=embedding,
                payload={
                    "embedding_text": column,
                }
            )
            column_points.append(point)

        self._reset_collection(self.column_collection)
        self.qdrant_client.upload_points(self.column_collection, column_points)

    def _reset_collection(self, collection: str):
        if self.qdrant_client.collection_exists(collection):
            self.qdrant_client.delete_collection(collection)

        self.qdrant_client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=self.encoder.get_dimension(), distance=Distance.COSINE),
        )

    def search_rows(self, query, limit):
        payloads = self._search_collection(self.row_collection, query, limit)

        results = []
        for payload in payloads:
            del payload["embedding_text"]
            results.append(payload)
        return results

    def search_columns(self, query, limit):
        payloads = self._search_collection(self.column_collection, query, limit)
        return [payload["embedding_text"] for payload in payloads]

    def _search_collection(self, collection: str, query: str, limit: int) -> list[dict]:
        query_embedding = self.encoder.encode(query)
        results = self.qdrant_client.query_points(
            collection_name=collection,
            query=query_embedding,
            with_payload=True,
            limit=limit
        ).points

        results = sorted(
            results,
            key=lambda result: result.score,
            reverse=True,
        )

        payloads = [result.payload for result in results]
        return payloads