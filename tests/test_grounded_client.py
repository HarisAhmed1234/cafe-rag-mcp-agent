import asyncio
from types import SimpleNamespace as NS
from client.main import answer_with_retrieval

class Session:
    def __init__(self, error=False): self.calls=[]; self.error=error
    async def call_tool(self, name, args):
        self.calls.append((name,args))
        return NS(is_error=self.error,content=[NS(text='source: faq.txt No phone number here.')])

def test_no_model_tool_call_forces_retrieval_before_generation():
    session=Session(); calls=[]
    def generate(context, question):
        calls.append((context,question)); return 'Not in retrieved material.'
    answer=asyncio.run(answer_with_retrieval(session,'phone?',{'message':{}},answer_fn=generate,log=lambda _:None))
    assert session.calls == [('search',{'query':'phone?','top_k':5})]
    assert calls and answer == 'Not in retrieved material.'

def test_failed_retrieval_never_generates_factual_answer():
    session=Session(error=True)
    def generate(*args): raise AssertionError('must not generate')
    answer=asyncio.run(answer_with_retrieval(session,'phone?',{'message':{}},answer_fn=generate,log=lambda _:None))
    assert 'cannot establish' in answer
