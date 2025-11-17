import os
from datetime import datetime, timedelta, date
import random
from flask import Flask
from models import db, User, AbsenceRecord, Atestado, RegistroPonto
from config import DATABASE_PATH

# Configurações do Flask para inicializar o DB
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{DATABASE_PATH}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

def generate_test_data(num_users=10, start_date=None, end_date=None, recreate_db=False):
    with app.app_context():
        if recreate_db and os.path.exists(DATABASE_PATH):
            os.remove(DATABASE_PATH)
            print("Banco de dados existente removido.")

        db.create_all() # Garante que as tabelas existem

        if db.session.query(User).first() and not recreate_db:
            print("Dados já existem no banco de dados. Pulando a geração de dados de teste. Use recreate_db=True para forçar.")
            return

        print("Gerando dados de teste...")

        if start_date is None:
            start_date = datetime.now() - timedelta(days=365 * 2) # Últimos 2 anos
        if end_date is None:
            end_date = datetime.now()

        users = []
        for i in range(num_users):
            user = User(username=f'user{i+1}', email=f'user{i+1}@example.com', password_hash='pbkdf2:sha256:150000$hN$hN', is_admin=(i==0))
            users.append(user)
            db.session.add(user)
        db.session.commit()

        absence_types = ['Doença', 'Consulta Médica', 'Licença', 'Problema Pessoal', 'Luto']
        absence_statuses = ['approved', 'pending', 'rejected']

        for user in users:
            current_date = start_date
            while current_date <= end_date:
                # Gerar registros de ponto
                if random.random() < 0.9: # 90% dos dias o funcionário trabalha
                    # Entrada entre 8h e 9h
                    entrada_hour = random.randint(8, 9)
                    entrada_minute = random.randint(0, 59)
                    timestamp_entrada = datetime(current_date.year, current_date.month, current_date.day, entrada_hour, entrada_minute, random.randint(0,59))
                    db.session.add(RegistroPonto(user_id=user.id, timestamp=timestamp_entrada, tipo='entrada'))

                    # Saída entre 17h e 18h
                    saida_hour = random.randint(17, 18)
                    saida_minute = random.randint(0, 59)
                    timestamp_saida = datetime(current_date.year, current_date.month, current_date.day, saida_hour, saida_minute, random.randint(0,59))
                    db.session.add(RegistroPonto(user_id=user.id, timestamp=timestamp_saida, tipo='saida'))

                # Gerar registros de ausência
                if random.random() < 0.07: # 7% de chance de ter uma ausência em um dia específico
                    absence_record = AbsenceRecord(
                        user_id=user.id,
                        absence_date=current_date.date(),
                        status=random.choice(absence_statuses),
                        admin_notes=f'Nota para ausência de {current_date.date()}'
                    )
                    db.session.add(absence_record)
                    db.session.flush() # Para obter o ID da absence_record antes do commit

                    # 80% de chance de ter um atestado associado à ausência
                    if random.random() < 0.8 and absence_record.status == 'approved':
                        appointment_time = datetime(current_date.year, current_date.month, current_date.day, random.randint(9, 16), random.randint(0,59))
                        atestado = Atestado(
                            user_id=user.id,
                            absence_record_id=absence_record.id,
                            filename=f'atestado_{user.username}_{current_date.date()}.pdf',
                            appointment_datetime=appointment_time,
                            dados_extraidos=random.choice(absence_types),
                            status='accepted' # Status do atestado
                        )
                        db.session.add(atestado)

                current_date += timedelta(days=1)
        db.session.commit()
        print("Dados de teste gerados com sucesso!")

if __name__ == '__main__':
    # Rode este script para gerar/regerar os dados de teste
    generate_test_data(recreate_db=True)