import os
import io
import base64
from datetime import datetime, timedelta, date
import random
import joblib # Para carregar o modelo

from flask import Flask, render_template, send_from_directory, send_file, url_for, request, redirect, jsonify, make_response
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from config import DATABASE_PATH, MODEL_PATH, FLASK_DEBUG
from models import db, User, AbsenceRecord, Atestado, RegistroPonto
from data_generator import generate_test_data # Importa a função de geração de dados

# Configurações do Flask
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{DATABASE_PATH}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.debug = FLASK_DEBUG # Use a flag do config.py
db.init_app(app) # Inicializa o db com a aplicação Flask

# --- Carregar o modelo de ML treinado (se existir) ---
model = None
model_features = None
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        model_features = joblib.load(MODEL_PATH.replace('.pkl', '_features.pkl'))
        print(f"Modelo de ML e features carregados de {MODEL_PATH}")
    except Exception as e:
        print(f"Erro ao carregar o modelo de ML: {e}")
else:
    print(f"Modelo de ML não encontrado em {MODEL_PATH}. Treine-o usando ml_model_trainer.py")


# --- Função para gerar gráficos e retornar como base64 ---
def plot_to_base64(fig):
    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    img_buffer.seek(0)
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
    plt.close(fig) # Fecha a figura para liberar memória
    return f"data:image/png;base64,{img_base64}"


THEME_STYLES = {
    'light': {
        'figure': '#ffffff',
        'axes': '#fdfdfd',
        'primary_text': '#333333',
        'secondary_text': '#555555',
        'accent': '#0056b3',
        'accent_alt': '#007bff',
        'grid': '#d0d0d0',
        'border': '#cccccc',
        'legend_face': '#fdfdfd',
        'table_header_bg': '#f2f2f2',
        'table_row_alt': '#f9f9f9',
        'table_hover': '#f1f1f1',
        'risk_high': '#ffe6e6',
    },
    'dark': {
        'figure': '#121212',
        'axes': '#1e1e1e',
        'primary_text': '#e0e0e0',
        'secondary_text': '#a0a0a0',
        'accent': '#0095ff',
        'accent_alt': '#40afff',
        'grid': '#333333',
        'border': '#333333',
        'legend_face': '#1e1e1e',
        'table_header_bg': '#1e1e1e',
        'table_row_alt': '#1a1a1a',
        'table_hover': '#222222',
        'risk_high': '#5c1f1f',
    },
}


def get_active_theme():
    theme = request.cookies.get('theme', 'light')
    return theme if theme in THEME_STYLES else 'light'


def toggle_theme_value(current_theme):
    return 'dark' if current_theme == 'light' else 'light'


def apply_theme(fig, ax, theme, show_grid=True):
    colors = THEME_STYLES.get(theme, THEME_STYLES['light'])
    fig.patch.set_facecolor(colors['figure'])
    ax.set_facecolor(colors['axes'])

    if show_grid:
        ax.grid(True, color=colors['grid'], alpha=0.3)
    else:
        ax.grid(False)

    ax.tick_params(axis='x', colors=colors['primary_text'])
    ax.tick_params(axis='y', colors=colors['primary_text'])

    for label in ax.get_xticklabels():
        label.set_color(colors['primary_text'])
    for label in ax.get_yticklabels():
        label.set_color(colors['primary_text'])

    ax.xaxis.label.set_color(colors['primary_text'])
    ax.yaxis.label.set_color(colors['primary_text'])
    ax.title.set_color(colors['primary_text'])

    for spine in ax.spines.values():
        spine.set_color(colors['border'])

    legend = ax.get_legend()
    if legend:
        legend.get_frame().set_facecolor(colors['legend_face'])
        legend.get_frame().set_edgecolor(colors['border'])
        for text in legend.get_texts():
            text.set_color(colors['primary_text'])

    return colors


def get_palette(theme, chart_type, n_colors):
    if n_colors is None or n_colors <= 0:
        return None

    if chart_type == 'pie':
        return sns.color_palette('pastel', n_colors=n_colors) if theme == 'light' else sns.color_palette('viridis', n_colors=n_colors)

    if chart_type == 'bar':
        return sns.color_palette('Blues', n_colors=n_colors) if theme == 'light' else sns.color_palette('rocket', n_colors=n_colors)

    if chart_type == 'ml':
        return sns.color_palette('YlOrRd_r', n_colors=n_colors) if theme == 'light' else sns.color_palette('flare', n_colors=n_colors)

    return sns.color_palette('Blues', n_colors=n_colors)


def create_message_figure(message, theme):
    colors = THEME_STYLES.get(theme, THEME_STYLES['light'])
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(colors['figure'])
    ax.set_facecolor(colors['axes'])
    ax.axis('off')
    ax.text(0.5, 0.5, message, ha='center', va='center', fontsize=14, color=colors['primary_text'])
    return fig


def generate_dashboard_assets(theme):
    colors = THEME_STYLES.get(theme, THEME_STYLES['light'])

    users_df = pd.read_sql_table('user', db.engine)
    absence_records_df = pd.read_sql_table('absence_record', db.engine)
    atestados_df = pd.read_sql_table('atestado', db.engine)
    registro_ponto_df = pd.read_sql_table('registro_ponto', db.engine)

    absence_records_df['absence_date'] = pd.to_datetime(absence_records_df['absence_date'])
    atestados_df['upload_timestamp'] = pd.to_datetime(atestados_df['upload_timestamp'])
    atestados_df['appointment_datetime'] = pd.to_datetime(atestados_df['appointment_datetime'])
    registro_ponto_df['timestamp'] = pd.to_datetime(registro_ponto_df['timestamp'])

    figures = {}
    metrics = {}

    approved_absences = absence_records_df[absence_records_df['status'] == 'approved'].copy()
    approved_absences['month'] = approved_absences['absence_date'].dt.to_period('M')
    monthly_absences = approved_absences.groupby('month').size().reset_index(name='count')
    if not monthly_absences.empty:
        monthly_absences['month'] = monthly_absences['month'].dt.to_timestamp()
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        sns.lineplot(x='month', y='count', data=monthly_absences, marker='o', ax=ax1, color=colors['accent'])
        ax1.set_title('Total de Ausências Aprovadas por Mês')
        ax1.set_xlabel('Mês')
        ax1.set_ylabel('Número de Ausências')
        ax1.tick_params(axis='x', rotation=45)
        apply_theme(fig1, ax1, theme)
        fig1.tight_layout()
        figures['monthly_absences'] = fig1
    else:
        figures['monthly_absences'] = None

    status_counts = absence_records_df['status'].value_counts()
    if not status_counts.empty:
        fig2, ax2 = plt.subplots(figsize=(8, 8))
        palette = get_palette(theme, 'pie', len(status_counts))
        wedges, texts, autotexts = ax2.pie(
            status_counts,
            labels=status_counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=palette,
            textprops={'color': colors['primary_text']}
        )
        ax2.set_title('Distribuição de Ausências por Status')
        apply_theme(fig2, ax2, theme, show_grid=False)
        for text in texts:
            text.set_color(colors['primary_text'])
        for autotext in autotexts:
            autotext.set_color(colors['primary_text'])
        ax2.axis('equal')
        fig2.tight_layout()
        figures['absence_status_distribution'] = fig2
    else:
        figures['absence_status_distribution'] = None

    if not atestados_df.empty and 'dados_extraidos' in atestados_df.columns:
        valid_atestados = atestados_df[
            (atestados_df['dados_extraidos'].notna()) & (atestados_df['status'] == 'accepted')
        ]
        if not valid_atestados.empty:
            atestado_types = valid_atestados['dados_extraidos'].value_counts()
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            palette = get_palette(theme, 'bar', len(atestado_types))
            sns.barplot(x=atestado_types.index, y=atestado_types.values, ax=ax3, palette=palette)
            ax3.set_title('Tipos de Atestado Aceitos')
            ax3.set_xlabel('Tipo de Atestado')
            ax3.set_ylabel('Contagem')
            ax3.tick_params(axis='x', rotation=45)
            apply_theme(fig3, ax3, theme)
            fig3.tight_layout()
            figures['atestado_types'] = fig3
        else:
            figures['atestado_types'] = None
    else:
        figures['atestado_types'] = None

    absences_per_user = approved_absences['user_id'].value_counts().head(5).reset_index(name='count')
    absences_per_user.columns = ['user_id', 'count']
    if not absences_per_user.empty:
        top_absent_users_data = users_df[users_df['id'].isin(absences_per_user['user_id'])].copy()
        top_absent_users_data = absences_per_user.merge(
            top_absent_users_data[['id', 'username']], left_on='user_id', right_on='id'
        )
        fig4, ax4 = plt.subplots(figsize=(10, 6))
        palette = get_palette(theme, 'bar', len(top_absent_users_data))
        sns.barplot(x='username', y='count', data=top_absent_users_data, ax=ax4, palette=palette)
        ax4.set_title('Top 5 Funcionários com Mais Ausências Aprovadas')
        ax4.set_xlabel('Funcionário')
        ax4.set_ylabel('Número de Ausências')
        ax4.tick_params(axis='x', rotation=45)
        apply_theme(fig4, ax4, theme)
        fig4.tight_layout()
        figures['top_absent_users'] = fig4
    else:
        figures['top_absent_users'] = None

    daily_logs = registro_ponto_df.groupby([registro_ponto_df['user_id'], registro_ponto_df['timestamp'].dt.date])
    hours_worked_data = []
    for (user_id, day), group in daily_logs:
        entradas = group[group['tipo'] == 'entrada']['timestamp']
        saidas = group[group['tipo'] == 'saida']['timestamp']
        if not entradas.empty and not saidas.empty:
            primeira_entrada = entradas.min()
            ultima_saida = saidas.max()
            if ultima_saida > primeira_entrada and ultima_saida.date() == primeira_entrada.date():
                duration = (ultima_saida - primeira_entrada).total_seconds() / 3600
                hours_worked_data.append({'user_id': user_id, 'date': day, 'hours': duration})

    if hours_worked_data:
        hours_df = pd.DataFrame(hours_worked_data)
        avg_hours_per_user = hours_df.groupby('user_id')['hours'].mean().reset_index()
        avg_hours_per_user = avg_hours_per_user.merge(users_df[['id', 'username']], left_on='user_id', right_on='id')
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        palette = get_palette(theme, 'bar', len(avg_hours_per_user))
        sns.barplot(
            x='username',
            y='hours',
            data=avg_hours_per_user.sort_values(by='hours', ascending=False),
            ax=ax5,
            palette=palette
        )
        ax5.set_title('Média de Horas Trabalhadas por Dia (por Funcionário)')
        ax5.set_xlabel('Funcionário')
        ax5.set_ylabel('Média de Horas')
        ax5.tick_params(axis='x', rotation=45)
        apply_theme(fig5, ax5, theme)
        fig5.tight_layout()
        figures['avg_hours_worked'] = fig5
    else:
        figures['avg_hours_worked'] = None

    total_absences = len(absence_records_df)
    unique_absent_employees = absence_records_df['user_id'].nunique()
    total_employees = len(users_df)

    first_date = absence_records_df['absence_date'].min()
    last_date = absence_records_df['absence_date'].max()

    if pd.isna(first_date) or pd.isna(last_date):
        total_work_days_in_period = 0
    else:
        date_range = pd.date_range(start=first_date, end=last_date, freq='B')
        total_work_days_in_period = len(date_range)

    if total_employees > 0 and total_work_days_in_period > 0:
        total_possible_work_days = total_employees * total_work_days_in_period
        absenteeism_rate = (len(approved_absences) / total_possible_work_days) * 100 if total_possible_work_days > 0 else 0
    else:
        absenteeism_rate = 0

    metrics['total_absences'] = total_absences
    metrics['unique_absent_employees'] = unique_absent_employees
    metrics['total_employees'] = total_employees
    metrics['absenteeism_rate'] = f"{absenteeism_rate:.2f}%"

    return figures, metrics


def generate_ml_assets(theme):
    prediction_results = []
    figures = {}

    if model and model_features:
        try:
            users_df = pd.read_sql_table('user', db.engine)
            absence_records_df = pd.read_sql_table('absence_record', db.engine)

            today = date.today()
            prediction_dates = [today + timedelta(days=i) for i in range(1, 8)]

            prediction_data = []
            for user_id in users_df['id']:
                for p_date in prediction_dates:
                    prediction_data.append({'user_id': user_id, 'absence_date': p_date})

            df_predict = pd.DataFrame(prediction_data)
            df_predict['absence_date'] = pd.to_datetime(df_predict['absence_date'])
            df_predict['day_of_week'] = df_predict['absence_date'].dt.dayofweek
            df_predict['month'] = df_predict['absence_date'].dt.month
            df_predict['day_of_month'] = df_predict['absence_date'].dt.day
            df_predict['is_weekend'] = ((df_predict['day_of_week'] == 5) | (df_predict['day_of_week'] == 6)).astype(int)

            df_predict['previous_absence_7_days'] = 0.0
            absence_records_df['absence_date'] = pd.to_datetime(absence_records_df['absence_date'])

            for index, row in df_predict.iterrows():
                user_id = row['user_id']
                target_datetime = pd.to_datetime(row['absence_date'].date())
                seven_days_ago_datetime = target_datetime - timedelta(days=7)
                recent_absences = absence_records_df[
                    (absence_records_df['user_id'] == user_id) &
                    (absence_records_df['absence_date'] >= seven_days_ago_datetime) &
                    (absence_records_df['absence_date'] < target_datetime) &
                    (absence_records_df['status'] == 'approved')
                ]
                df_predict.loc[index, 'previous_absence_7_days'] = len(recent_absences)

            X_predict = df_predict[model_features]
            probabilities = model.predict_proba(X_predict)[:, 1]
            df_predict['absence_probability'] = probabilities

            high_risk_absences = df_predict[df_predict['absence_probability'] > 0.3].sort_values(
                by=['absence_date', 'absence_probability'], ascending=[True, False]
            )

            high_risk_absences = high_risk_absences.merge(users_df[['id', 'username']], left_on='user_id', right_on='id')
            prediction_records = high_risk_absences.to_dict('records')

            for record in prediction_records:
                record['absence_date'] = record['absence_date'].strftime('%d/%m/%Y')
                record['absence_probability'] = f"{record['absence_probability']:.2f}"

            prediction_results = prediction_records

            if not high_risk_absences.empty:
                top_employees_risk = high_risk_absences.groupby('username')['absence_probability'].max().sort_values(ascending=False).head(10).reset_index()
                fig_ml, ax_ml = plt.subplots(figsize=(12, 7))
                palette = get_palette(theme, 'ml', len(top_employees_risk))
                sns.barplot(x='absence_probability', y='username', data=top_employees_risk, ax=ax_ml, palette=palette)
                ax_ml.set_title('Top 10 Funcionários com Maior Probabilidade de Ausência nos Próximos 7 Dias')
                ax_ml.set_xlabel('Probabilidade de Ausência (0-1)')
                ax_ml.set_ylabel('Funcionário')
                ax_ml.set_xlim(0, 1)
                apply_theme(fig_ml, ax_ml, theme)
                fig_ml.tight_layout()
                figures['top_risk_employees_chart'] = fig_ml
            else:
                figures['top_risk_employees_chart'] = None

        except Exception as e:
            print(f"Erro ao gerar previsões de ML: {e}")
            prediction_results.append({'error': f"Não foi possível gerar previsões. Verifique o modelo e os dados. Erro: {e}"})
            figures['top_risk_employees_chart'] = None
    else:
        prediction_results.append({'error': "Modelo de ML não carregado ou não treinado. Execute 'python ml_model_trainer.py'"})
        figures['top_risk_employees_chart'] = None

    return prediction_results, figures

# --- Rotas do Dashboard ---

@app.route('/')
def index():
    # Redireciona para o dashboard principal
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    theme = get_active_theme()
    figures, metrics = generate_dashboard_assets(theme)

    plots = {}
    for key, fig in figures.items():
        plots[key] = plot_to_base64(fig) if fig is not None else None

    return render_template('dashboard.html', plots=plots, metrics=metrics, theme=theme)

@app.route('/ml_predictions')
def ml_predictions():
    theme = get_active_theme()
    prediction_results, figures = generate_ml_assets(theme)

    ml_plots = {}
    for key, fig in figures.items():
        ml_plots[key] = plot_to_base64(fig) if fig is not None else None

    return render_template('ml_results.html', prediction_results=prediction_results, ml_plots=ml_plots, theme=theme)


@app.route('/toggle-theme', methods=['POST'])
def toggle_theme():
    current_theme = get_active_theme()
    new_theme = toggle_theme_value(current_theme)

    response = make_response(jsonify({'theme': new_theme}))
    response.set_cookie('theme', new_theme, max_age=60 * 60 * 24 * 365, samesite='Lax', path='/')
    return response


@app.route('/export/dashboard.pdf')
def export_dashboard_pdf():
    figures, _ = generate_dashboard_assets('light')
    pdf_buffer = io.BytesIO()
    added = False

    with PdfPages(pdf_buffer) as pdf:
        for fig in figures.values():
            if fig is None:
                continue
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)
            added = True

        if not added:
            placeholder = create_message_figure('Nenhum gráfico disponível para exportar.', 'light')
            pdf.savefig(placeholder, facecolor=placeholder.get_facecolor())
            plt.close(placeholder)

    pdf_buffer.seek(0)
    filename = f"dashboard_graficos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(pdf_buffer, mimetype='application/pdf', as_attachment=True, download_name=filename)


@app.route('/export/ml.pdf')
def export_ml_pdf():
    _, figures = generate_ml_assets('light')
    pdf_buffer = io.BytesIO()
    added = False

    with PdfPages(pdf_buffer) as pdf:
        for fig in figures.values():
            if fig is None:
                continue
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)
            added = True

        if not added:
            placeholder = create_message_figure('Nenhum gráfico disponível para exportar.', 'light')
            pdf.savefig(placeholder, facecolor=placeholder.get_facecolor())
            plt.close(placeholder)

    pdf_buffer.seek(0)
    filename = f"ml_graficos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(pdf_buffer, mimetype='application/pdf', as_attachment=True, download_name=filename)


# Para servir arquivos estáticos (CSS)
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    # Antes de rodar o app, garanta que:
    # 1. Os dados de teste foram gerados: python data_generator.py
    # 2. O modelo foi treinado: python ml_model_trainer.py
    
    # Comentar a linha abaixo se já tiver rodado data_generator.py separadamente
    # with app.app_context():
    #     generate_test_data() 
        
    app.run(debug=FLASK_DEBUG, port=5001)