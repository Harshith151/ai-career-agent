import os
import json
from sqlalchemy import create_engine, Column, Integer, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from openai import OpenAI

Base = declarative_base()

class KnowledgeBase(Base):
    __tablename__ = "knowledge_base"
    id = Column(Integer, primary_key=True)
    question = Column(Text)
    answer = Column(Text)
    embedding = Column(Text)

class UnknownQuestion(Base):
    __tablename__ = "unknown_questions"
    id = Column(Integer, primary_key=True)
    question = Column(Text)

class DatabaseManager:

    def __init__(self):
        self.engine = create_engine("sqlite:///./knowledge.db")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # ---------------------------
    # UNKNOWN QUESTIONS
    # ---------------------------

    def get_unknown_questions(self):
        session = self.Session()
        questions = session.query(UnknownQuestion).all()
        session.close()
        return questions

    def answer_unknown_question(self, question_id, answer):
        session = self.Session()

        unknown = session.query(UnknownQuestion).filter_by(id=question_id).first()
        if not unknown:
            session.close()
            return False

        embedding = self.get_embedding(unknown.question)

        session.add(
            KnowledgeBase(
                question=unknown.question,
                answer=answer,
                embedding=json.dumps(embedding)
            )
        )

        session.delete(unknown)
        session.commit()
        session.close()

        return True

    # ---------------------------
    # CORE KNOWLEDGE METHODS
    # ---------------------------

    def store_unknown_question(self, question):
        session = self.Session()
        session.add(UnknownQuestion(question=question))
        session.commit()
        session.close()

    def add_knowledge(self, question, answer):
        embedding = self.get_embedding(question)
        session = self.Session()
        session.add(
            KnowledgeBase(
                question=question,
                answer=answer,
                embedding=json.dumps(embedding)
            )
        )
        session.commit()
        session.close()

    def search_knowledge(self, question, threshold=0.70):
        query_embedding = self.get_embedding(question)
        session = self.Session()
        entries = session.query(KnowledgeBase).all()

        best_score = 0
        best_answer = None

        for entry in entries:
            stored_embedding = json.loads(entry.embedding)
            score = self.cosine_similarity(query_embedding, stored_embedding)
            if score > best_score:
                best_score = score
                best_answer = entry.answer

        session.close()

        if best_score > threshold:
            return best_answer, best_score
        return None, 0

    def get_embedding(self, text):
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def cosine_similarity(self, a, b):
        dot = sum(x*y for x,y in zip(a,b))
        norm_a = sum(x*x for x in a) ** 0.5
        norm_b = sum(x*x for x in b) ** 0.5
        return dot / (norm_a * norm_b)
    
    def store_feedback(self, question, answer, helpful):
        session = self.Session()
        session.add(
            FeedbackLog(
                question=question,
                answer=answer,
                helpful=1 if helpful else 0
            )
        )
        session.commit()
        session.close()
    
    def get_analytics(self):
        session = self.Session()

        total_unknown = session.query(UnknownQuestion).count()
        total_knowledge = session.query(KnowledgeBase).count()
        total_feedback = session.query(FeedbackLog).count()

        helpful_count = session.query(FeedbackLog).filter_by(helpful=1).count()
        not_helpful_count = session.query(FeedbackLog).filter_by(helpful=0).count()

        session.close()

        return {
            "total_unknown": total_unknown,
            "total_knowledge": total_knowledge,
            "total_feedback": total_feedback,
            "helpful": helpful_count,
            "not_helpful": not_helpful_count
        }

class FeedbackLog(Base):
    __tablename__ = "feedback_logs"
    id = Column(Integer, primary_key=True)
    question = Column(Text)
    answer = Column(Text)
    helpful = Column(Integer)  # 1 = helpful, 0 = not helpful