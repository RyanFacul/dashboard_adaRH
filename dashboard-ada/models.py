from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

# Instância do SQLAlchemy que será inicializada no app.py
db = SQLAlchemy()

# --- Definição das Tabelas (SQLAlchemy Models) ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    is_admin = db.Column(db.Boolean, default=False)
    absence_records = db.relationship('AbsenceRecord', backref='user', lazy='dynamic')
    registro_pontos = db.relationship('RegistroPonto', backref='user', lazy='dynamic')
    atestados = db.relationship('Atestado', backref='user', lazy='dynamic')

    def __repr__(self):
        return f'<User {self.username}>'

class AbsenceRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    absence_date = db.Column(db.Date, nullable=False)
    status = db.Column(db.String(50), nullable=False) # e.g., 'pending', 'approved', 'rejected'
    admin_notes = db.Column(db.Text)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    atestado = db.relationship('Atestado', backref='absence_record', uselist=False)

    def __repr__(self):
        return f'<AbsenceRecord {self.absence_date} - User {self.user_id}>'

class Atestado(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(128))
    upload_timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    appointment_datetime = db.Column(db.DateTime)
    dados_extraidos = db.Column(db.Text) # e.g., 'Doença', 'Consulta', 'Licença'
    status = db.Column(db.String(20), default='pending') # Status do atestado em si
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    absence_record_id = db.Column(db.Integer, db.ForeignKey('absence_record.id'), unique=True)

    def __repr__(self):
        return f'<Atestado {self.filename or self.id}>'

class RegistroPonto(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, nullable=False)
    tipo = db.Column(db.String(10), nullable=False) # 'entrada' ou 'saida'
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))

    def __repr__(self):
        return f'<RegistroPonto {self.timestamp} - {self.tipo}>'