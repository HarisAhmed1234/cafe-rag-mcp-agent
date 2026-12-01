import asyncio
import re
import streamlit as st
from client.react_agent import CHALLENGE
from client.ui_backend import execute, inspect_backend

st.set_page_config(page_title='The Wandering Kettle', layout='wide')
st.title('The Wandering Kettle — AI Knowledge Assistant')
st.caption('Ask about the café using source retrieval and MCP tools.')
if 'question' not in st.session_state: st.session_state.question=''
if 'result' not in st.session_state: st.session_state.result=None
with st.sidebar:
    st.header('Diagnostics and MCP tools')
    if st.button('Check services'):
        with st.spinner('Checking services without model inference...'):
            st.session_state.diagnostics=asyncio.run(inspect_backend())
    diag=st.session_state.get('diagnostics')
    if diag:
        st.write('Model:',diag['model'])
        for key in ('ollama','mcp','chroma'): st.write(f"{key.upper()}: {'connected' if diag[key] else 'unavailable'}")
        for error in diag['errors']: st.warning(error)
        for tool in diag['tools']:
            with st.expander(tool['name']): st.write(tool['description'])
    if st.button('Reset conversation and trace'):
        st.session_state.question=''; st.session_state.result=None; st.rerun()
presets=['Choose a preset',CHALLENGE,'What time does the café close on Friday?','What dairy-free options are available?','What is the owner’s phone number?']
choice=st.selectbox('Optional editable preset',presets)
if st.button('Use preset') and choice != presets[0]: st.session_state.question=choice
with st.form('ask'):
    mode=st.selectbox('Mode',['One-Shot RAG','Iterative ReAct Agent'])
    question=st.text_area('Your question',key='question',height=120)
    submitted=st.form_submit_button('Submit')
if submitted:
    if not question.strip(): st.warning('Enter a question first.')
    else:
        with st.spinner('Consulting the model and café documents...'):
            st.session_state.result=asyncio.run(execute(mode,question.strip()))
result=st.session_state.result
if result:
    if result['status']=='error': st.error('Execution error: '+result['answer'])
    else:
        if result['status']=='fallback': st.warning('The application could not produce a verified answer. Check the trace and service diagnostics.')
        st.subheader('Model answer' if result['status']=='model_answer' else 'Application safe fallback')
        st.write(result['answer'])
        st.caption('If the retrieved evidence does not establish an answer, the assistant should say so; inspect the passages below.')
    st.subheader('Actual execution trace and retrieved passages')
    groups=[]
    for event in result['events']:
        match=re.match(r'Iteration (\d+):', event)
        if match:
            groups.append((f'Iteration {match.group(1)}', [event]))
        elif groups:
            groups[-1][1].append(event)
        else:
            groups.append(('MCP execution', [event]))
    for label,events in groups:
        body='\n\n'.join(events)
        if 'rejected' in body.lower() or 'deferred' in body.lower(): label += ' — rejected / deferred'
        with st.expander(label): st.text(body)
