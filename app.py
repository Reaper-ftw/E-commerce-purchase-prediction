"""Interactive deployment of the E-Commerce Purchase Prediction project."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

st.set_page_config(page_title='E-Commerce Purchase Prediction', page_icon='🛍️', layout='wide')
st.markdown('''<style>
.stApp {background:#0b1018;color:#edf3fa;}
.block-container {max-width:1120px;padding-top:3rem;padding-bottom:3rem;}
h1 {font-size:2.8rem!important;letter-spacing:-.06rem;}
div[data-testid="stForm"] {border-color:#253247;border-radius:18px;background:#101a28;}
div[data-testid="stMetric"] {background:#152132;padding:18px;border-radius:12px;}
.stButton>button[kind="primary"],.stFormSubmitButton>button {background:#67e8c4;color:#091b1b;border:0;font-weight:600;}
@media(max-width:600px){h1{font-size:2.1rem!important;}.block-container{padding-top:1.5rem;}}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).with_name("purchase_model.joblib"))


bundle = load_bundle()
model, features, metrics = bundle['model'], bundle['features'], bundle['metrics']


def load_example(name):
    for feature, value in bundle['examples'][name].items():
        st.session_state[feature] = int(value) if feature in ('Administrative', 'Informational', 'ProductRelated') else float(value)
    st.session_state.pop('prediction', None)


st.caption('SESSION ANALYTICS  /  DECISION TREE CLASSIFIER')
st.title('Will this session become a purchase?')
st.write('Explore how browsing activity shapes a shopping session’s predicted outcome.')
left, right = st.columns([2, 1])
with left:
    st.subheader('Session details')
    st.caption('Try a held-out example or enter your own session values. Durations are in seconds.')
    example_left, example_right = st.columns(2)
    example_left.button('Load purchase example', on_click=load_example, args=('Purchase example',), use_container_width=True)
    example_right.button('Load browsing example', on_click=load_example, args=('Browsing example',), use_container_width=True)
    defaults = bundle['examples']['Purchase example']
    for feature in features:
        if feature not in st.session_state:
            value = defaults[feature]
            st.session_state[feature] = int(value) if feature in ('Administrative', 'Informational', 'ProductRelated') else float(value)
    with st.form('shopping_session'):
        counts, durations = st.columns(2)
        with counts:
            st.markdown('**Pages visited**')
            administrative = st.number_input('Administrative pages', min_value=0, max_value=1000, step=1, key='Administrative')
            informational = st.number_input('Informational pages', min_value=0, max_value=1000, step=1, key='Informational')
            products = st.number_input('Product pages', min_value=0, max_value=1000, step=1, key='ProductRelated')
        with durations:
            st.markdown('**Time on pages**')
            administrative_time = st.number_input('Administrative duration (seconds)', min_value=0.0, max_value=1000000.0, step=10.0, key='Administrative_Duration')
            informational_time = st.number_input('Informational duration (seconds)', min_value=0.0, max_value=1000000.0, step=10.0, key='Informational_Duration')
            product_time = st.number_input('Product duration (seconds)', min_value=0.0, max_value=1000000.0, step=10.0, key='ProductRelated_Duration')
        st.markdown('**Engagement signals**')
        bounce_col, exit_col, value_col = st.columns(3)
        bounce = bounce_col.number_input('Bounce rate', min_value=0.0, max_value=1.0, step=0.001, format='%.4f', key='BounceRates', help='A rate between 0 and 1. The training dataset contains rates up to 0.2.')
        exit_rate = exit_col.number_input('Exit rate', min_value=0.0, max_value=1.0, step=0.001, format='%.4f', key='ExitRates')
        page_value = value_col.number_input('Page value', min_value=0.0, max_value=1000000.0, step=1.0, key='PageValues', help='Historical analytics value for pages viewed before a transaction. This demo assumes this feature is already available.')
        submitted = st.form_submit_button('Predict purchase', type='primary', use_container_width=True)
    if submitted:
        values = [administrative, administrative_time, informational, informational_time,
                  products, product_time, bounce, exit_rate, page_value]
        session = pd.DataFrame([values], columns=features)
        probability = float(model.predict_proba(session)[0, list(model.classes_).index(True)])
        purchase = bool(model.predict(session)[0])
        st.session_state['prediction'] = {'probability': probability, 'purchase': purchase, 'values': values}

with right:
    st.subheader('Prediction')
    result = st.session_state.get('prediction')
    if result:
        st.metric('Model purchase score', f"{result['probability']:.1%}")
        st.success('Purchase likely' if result['purchase'] else 'No purchase predicted')
        st.caption('This score is the purchase share in the decision tree’s matching training leaf.')
        with st.expander('Values used for this prediction'):
            st.dataframe(pd.DataFrame({'Feature':features, 'Value':result['values']}), hide_index=True, use_container_width=True)
    else:
        st.info('Select Predict purchase to see the result for the submitted session.')
    st.divider()
    st.markdown('**Held-out model performance**')
    st.metric('F1 score', f"{metrics['f1']:.3f}")
    st.caption(f"Tested on {metrics['test_sessions']:,} sessions · trained on {metrics['training_sessions']:,} sessions")
    st.caption('Decision tree · maximum depth 5 · stratified 70/30 split')

with st.expander('Model performance and feature importance'):
    cols = st.columns(4)
    for col, key in zip(cols, ('accuracy', 'precision', 'recall', 'f1')):
        col.metric(key.capitalize(), f"{metrics[key]:.3f}")
    st.bar_chart(pd.DataFrame({'Importance':model.feature_importances_}, index=features).sort_values('Importance'))
    st.caption('Importances summarize the trained tree across all sessions.')
    fig, ax = plt.subplots(figsize=(15, 7))
    plot_tree(model, feature_names=features, class_names=['No purchase','Purchase'], filled=True, max_depth=2, fontsize=8, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    st.caption('First two levels of the depth-5 tree. Lower branches are collapsed.')

st.divider()
st.caption('Educational session classification demo. Page value is a historical analytics feature, so results depend on its availability when scoring.')
st.markdown('Dataset · [Sakar & Kastro, Online Shoppers Purchasing Intention (UCI, 2018)](https://doi.org/10.24432/C5F88Q) · CC BY 4.0')
st.link_button('View project on GitHub', 'https://github.com/Reaper-ftw/E-commerce-purchase-prediction')
