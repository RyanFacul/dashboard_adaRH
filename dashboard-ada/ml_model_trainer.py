import pandas as pd
from flask import Flask
from models import db, User, AbsenceRecord, RegistroPonto
from config import DATABASE_PATH, MODEL_PATH
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib # Para salvar e carregar o modelo

# Configurações do Flask para inicializar o DB
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{DATABASE_PATH}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

def train_and_save_model():
    with app.app_context():
        print("Iniciando treinamento do modelo de Machine Learning...")

        # Carregar dados para Pandas
        absence_records_df = pd.read_sql_table('absence_record', db.engine)
        users_df = pd.read_sql_table('user', db.engine)

        # Pre-processamento: Juntar dados de ausência com informações do usuário
        absence_records_df['absence_date'] = pd.to_datetime(absence_records_df['absence_date'])
        
        # Criar um DataFrame de todos os dias possíveis para cada usuário no período
        all_dates = pd.DataFrame(
            pd.date_range(start=absence_records_df['absence_date'].min(), 
                          end=absence_records_df['absence_date'].max(), 
                          freq='D'), columns=['date_col']
        )
        all_users_dates = pd.merge(users_df[['id']], all_dates, how='cross')
        all_users_dates.rename(columns={'id': 'user_id', 'date_col': 'absence_date'}, inplace=True)
        
        # Marcar ausências
        all_users_dates['has_absence'] = 0
        
        # Merge para marcar os dias de ausência
        merged_df = pd.merge(all_users_dates, absence_records_df[['user_id', 'absence_date']],
                             on=['user_id', 'absence_date'], how='left', indicator=True)
        merged_df['has_absence'] = (merged_df['_merge'] == 'both').astype(int)
        
        # Feature Engineering
        df_ml = merged_df[['user_id', 'absence_date', 'has_absence']].copy()
        df_ml['day_of_week'] = df_ml['absence_date'].dt.dayofweek # Segunda=0, Domingo=6
        df_ml['month'] = df_ml['absence_date'].dt.month
        df_ml['day_of_month'] = df_ml['absence_date'].dt.day
        df_ml['is_weekend'] = ((df_ml['day_of_week'] == 5) | (df_ml['day_of_week'] == 6)).astype(int)

        # Adicionar uma feature de histórico de ausências (muito simplificado para o exemplo)
        # Poderia ser a média de ausências nos últimos N dias/semanas
        df_ml['previous_absence_7_days'] = df_ml.groupby('user_id')['has_absence'].transform(
            lambda x: x.shift(1).rolling(window=7, min_periods=1).sum()
        ).fillna(0)


        # Definir features (X) e target (y)
        features = ['user_id', 'day_of_week', 'month', 'day_of_month', 'is_weekend', 'previous_absence_7_days']
        X = df_ml[features]
        y = df_ml['has_absence']

        # Remover linhas com valores NaN que podem ter surgido do shift/rolling
        X = X.dropna()
        y = y[X.index] # Garantir que y corresponda a X

        if X.empty or y.empty:
            print("Não há dados suficientes para treinar o modelo após o pré-processamento.")
            return

        # Dividir dados em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y) # stratify para lidar com classes desbalanceadas

        # Treinar o modelo (RandomForestClassifier é robusto para este tipo de problema)
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced') # balanced para classes desbalanceadas
        model.fit(X_train, y_train)

        # Avaliar o modelo
        y_pred = model.predict(X_test)
        print(f"Acurácia: {accuracy_score(y_test, y_pred):.4f}")
        print("Relatório de Classificação:\n", classification_report(y_test, y_pred))

        # Salvar o modelo treinado
        joblib.dump(model, MODEL_PATH)
        print(f"Modelo treinado salvo em {MODEL_PATH}")
        
        # Salvar as features que o modelo espera para usar na predição
        joblib.dump(features, MODEL_PATH.replace('.pkl', '_features.pkl'))
        print(f"Features do modelo salvas em {MODEL_PATH.replace('.pkl', '_features.pkl')}")

if __name__ == '__main__':
    # Antes de rodar, garanta que os dados de teste foram gerados
    # python data_generator.py
    train_and_save_model()