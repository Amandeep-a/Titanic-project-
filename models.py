from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class PredictionRecord(db.Model):
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Input features
    pclass = db.Column(db.Integer)
    sex = db.Column(db.String(10))
    age = db.Column(db.Float)
    fare = db.Column(db.Float)
    sibsp = db.Column(db.Integer)
    parch = db.Column(db.Integer)
    embarked = db.Column(db.String(10))
    
    # Prediction output
    prediction = db.Column(db.Integer) # 1 for Survived, 0 for Not Survived
    probability = db.Column(db.Float)
    
    def to_dict(self):
        return {
            'id': self.id,
            'timestamp': self.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'pclass': self.pclass,
            'sex': self.sex,
            'age': self.age,
            'fare': self.fare,
            'sibsp': self.sibsp,
            'parch': self.parch,
            'embarked': self.embarked,
            'prediction': self.prediction,
            'probability': self.probability
        }
