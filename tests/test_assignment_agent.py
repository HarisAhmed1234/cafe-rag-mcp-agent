import asyncio
from types import SimpleNamespace as NS
from client.react_agent import run_agent

class Session:
    def __init__(self): self.calls = []
    async def list_tools(self):
        return NS(tools=[NS(name='search', description='Search', input_schema={'type':'object','properties':{'query':{'type':'string'}},'required':['query']})])
    async def call_tool(self, name, args):
        self.calls.append((name,args))
        return NS(is_error=False, content=[NS(text='source: faq.txt Evidence')])

def response(content='', name=None, args=None):
    calls = [{'function': {'name': name, 'arguments': args}}] if name else []
    return NS(message={'role':'assistant','content':content,'tool_calls':calls})

def test_iterates_and_retains_observations():
    session = Session()
    decisions = iter([response(name='search',args={'query':'pets'}),response(name='search',args={'query':'food'}),response(content='Answer [faq.txt]')])
    histories = []
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    answer = asyncio.run(run_agent(session,'question',chat=chat,trace=lambda _:None))
    assert answer == 'Answer [faq.txt]'
    assert len(session.calls) == 2
    assert any(m['role']=='tool' for m in histories[1])
    assert sum(m['role']=='tool' for m in histories[2]) == 2

def test_invalid_call_and_limit():
    session = Session()
    def chat(**kw): return response(name='unknown',args={})
    answer = asyncio.run(run_agent(session,'question',chat=chat,max_steps=2,trace=lambda _:None))
    assert 'iteration limit' in answer
    assert session.calls == []

def test_malformed_arguments_are_not_executed():
    session = Session()
    def chat(**kw): return response(name='search',args='not-json')
    answer = asyncio.run(run_agent(session,'question',chat=chat,max_steps=1,trace=lambda _:None))
    assert 'iteration limit' in answer and not session.calls

def test_tool_error_is_observed_and_cannot_count_as_evidence():
    class Failing(Session):
        async def call_tool(self, name, args):
            return NS(is_error=True, content=[NS(text='database unavailable')])
    decisions = iter([response(name='search', args={'query':'hours'}), response(content='unsupported'), response(name='search',args={'query':'hours'})])
    histories = []
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    answer = asyncio.run(run_agent(Failing(), 'question', chat=chat, max_steps=3, trace=lambda _:None))
    assert 'iteration limit' in answer
    assert any('database unavailable' in m.get('content','') for m in histories[1])
    assert any('no evidence' in m.get('content','') for m in histories[2])

def test_tool_exception_is_observed():
    class Failing(Session):
        async def call_tool(self, name, args):
            raise RuntimeError('connection lost')
    histories=[]
    def chat(**kw):
        histories.append(list(kw['messages']))
        return response(name='search',args={'query':'hours'})
    answer=asyncio.run(run_agent(Failing(),'question',chat=chat,max_steps=2,trace=lambda _:None))
    assert 'iteration limit' in answer
    assert any('connection lost' in m.get('content','') for m in histories[1])

def test_parallel_proposals_are_reconsidered_one_at_a_time():
    session = Session()
    first = response(name='search', args={'query':'pets'})
    first.message['tool_calls'].append({'function': {'name':'search','arguments':{'query':'food'}}})
    decisions = iter([first, response(name='search',args={'query':'food'}), response(content='Answer [faq.txt]')])
    histories=[]
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    assert asyncio.run(run_agent(session,'question',chat=chat,trace=lambda _:None)) == 'Answer [faq.txt]'
    assert [args['query'] for _, args in session.calls] == ['pets','food']
    assert len(histories[1][2]['tool_calls']) == 1

def test_unmentioned_animal_policy_fails_closed_with_source_excerpts():
    class DogEvidence(Session):
        async def call_tool(self, name, args):
            return NS(is_error=False, content=[NS(text='source: faq.txt Dogs are welcome on the terrace.')])
    decisions = iter([response(name='search',args={'query':'pets'}), response(content='Cats are allowed on the terrace.')])
    answer = asyncio.run(run_agent(DogEvidence(),'May I bring my cat?',chat=lambda **_:next(decisions),max_steps=2,trace=lambda _:None))
    assert 'Unable to verify' in answer
    assert 'Cats are allowed' not in answer
    assert 'Dogs are welcome' in answer

def test_missing_topic_defers_final_answer_until_evidence():
    class Topics(Session):
        async def call_tool(self, name, args):
            content = 'source: faq.txt Dogs are welcome' if args['query']=='pets' else 'source: menu_food.txt Rice porridge'
            return NS(is_error=False, content=[NS(text=content)])
    decisions=iter([response(name='search',args={'query':'pets'}), response(content='Premature'), response(name='search',args={'query':'food'}), response(content='Food options [faq.txt] [menu_food.txt]')])
    histories=[]
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    answer=asyncio.run(run_agent(Topics(),'What food and dog policies?',chat=chat,trace=lambda _:None))
    assert answer == 'Food options [faq.txt] [menu_food.txt]'
    assert any('menu_food.txt' in m.get('content','') for m in histories[2])

def test_allergy_coverage_requires_specific_details():
    class Allergens(Session):
        async def call_tool(self, name, args):
            text = ('source: allergens.txt PLEASE TELL US Ask the register.' if args['query']=='general'
                    else 'source: allergens.txt NUTS handled on the same surface; traces are possible.')
            return NS(is_error=False, content=[NS(text=text)])
    decisions=iter([response(name='search',args={'query':'general'}), response(content='Premature'), response(name='search',args={'query':'details'}), response(content='Nuts [allergens.txt]')])
    histories=[]
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    answer=asyncio.run(run_agent(Allergens(),'Any allergy considerations?',chat=chat,trace=lambda _:None))
    assert answer == 'Nuts [allergens.txt]'
    assert any('specific allergy' in m.get('content','') for m in histories[2])

def test_unsupported_animal_claim_is_corrected_then_model_can_answer():
    class Dogs(Session):
        async def call_tool(self, name, args):
            return NS(is_error=False, content=[NS(text='source: faq.txt Dogs are welcome on the terrace.')])
    decisions=iter([response(name='search',args={'query':'animals'}),
                    response(content='Cats are welcome [faq.txt].'),
                    response(content='The cat policy is not stated [faq.txt].')])
    histories=[]
    def chat(**kw):
        histories.append(list(kw['messages']))
        return next(decisions)
    answer=asyncio.run(run_agent(Dogs(),'May I bring a cat?',chat=chat,reviewer=lambda *args:(True,'supported'),trace=lambda _:None))
    assert answer == 'The cat policy is not stated [faq.txt].'
    assert any('Verification observation' in m.get('content','') for m in histories[-1])

def test_reviewer_rejection_can_be_revised():
    class Dogs(Session):
        async def call_tool(self, name, args):
            return NS(is_error=False, content=[NS(text='source: faq.txt Dogs are welcome on the terrace.')])
    decisions=iter([response(name='search',args={'query':'animals'}),
        response(content='The cat policy is unconfirmed [faq.txt].'),
        response(content='The cat policy is not stated [faq.txt].')])
    reviews=iter([(False,'unsupported detail'),(True,'supported')])
    histories=[]
    def chat(**kw): histories.append(list(kw['messages'])); return next(decisions)
    answer=asyncio.run(run_agent(Dogs(),'May I bring a cat?',chat=chat,reviewer=lambda *args:next(reviews),trace=lambda _:None))
    assert answer == 'The cat policy is not stated [faq.txt].'
    assert any('unsupported detail' in m.get('content','') for m in histories[-1])

def test_repeated_invalid_candidates_fail_closed():
    class Dogs(Session):
        async def call_tool(self, name, args):
            return NS(is_error=False, content=[NS(text='source: faq.txt Dogs are welcome on the terrace.')])
    decisions=iter([response(name='search',args={'query':'animals'})]+[response(content='Cats are welcome [faq.txt].')]*2)
    answer=asyncio.run(run_agent(Dogs(),'May I bring a cat?',chat=lambda **_:next(decisions),max_steps=3,trace=lambda _:None))
    assert 'Unable to verify' in answer and 'Dogs are welcome' in answer
    assert 'Cats are welcome' not in answer

def test_food_absence_contradicting_retrieved_examples_is_rejected():
    from client.react_agent import check_candidate
    answer='The specific items are not listed in the provided text [allergens.txt].'
    error,_=check_candidate(answer,'What food is available?', ['source: allergens.txt Rice porridge and vegetable sandwich.'], set())
    assert 'do list food options' in error

def test_animal_policy_requires_relevant_passage_before_final():
    class Policy(Session):
        async def call_tool(self,name,args):
            content = ('source: faq.txt WiFi is available.' if args['query']=='general' else 'source: faq.txt Dogs are welcome on the terrace.')
            return NS(is_error=False, content=[NS(text=content)])
    decisions=iter([response(name='search',args={'query':'general'}), response(content='The cat policy is not stated [faq.txt].'), response(name='search',args={'query':'animals'}), response(content='The cat policy is not stated [faq.txt].')])
    histories=[]
    def chat(**kw): histories.append(list(kw['messages'])); return next(decisions)
    answer=asyncio.run(run_agent(Policy(),'May I bring a cat?',chat=chat,reviewer=lambda *args:(True,'supported'),trace=lambda _:None))
    assert answer == 'The cat policy is not stated [faq.txt].'
    assert any('animal-policy passage' in m.get('content','') for m in histories[2])

def test_absence_claim_cannot_exceed_retrieved_passages():
    from client.react_agent import check_candidate
    error,_=check_candidate('There is no direct mention of outdoor seating in the provided documents [faq.txt].','Can I sit outside?', ['source: faq.txt WiFi is available.'], set())
    assert 'top-K' in error

def test_unrelated_animal_products_do_not_satisfy_faq_policy():
    class Mixed(Session):
        async def call_tool(self,name,args):
            text = ('[1] source: faq.txt\nWiFi is available.\n[2] source: allergens.txt\nWITHOUT ANIMAL PRODUCTS\nRice porridge.' if args['query']=='mixed' else 'source: faq.txt Dogs are welcome on the terrace.')
            return NS(is_error=False,content=[NS(text=text)])
    decisions=iter([response(name='search',args={'query':'mixed'}),response(content='The cat policy is not stated [faq.txt].'),response(name='search',args={'query':'pets'}),response(content='The cat policy is not stated [faq.txt].')])
    histories=[]
    def chat(**kw): histories.append(list(kw['messages'])); return next(decisions)
    answer=asyncio.run(run_agent(Mixed(),'May I bring a cat?',chat=chat,reviewer=lambda *args:(True,'supported'),trace=lambda _:None))
    assert answer == 'The cat policy is not stated [faq.txt].'
    assert any('animal-policy passage' in m.get('content','') for m in histories[2])

def test_menu_heading_is_not_food_evidence():
    class Menu(Session):
        async def call_tool(self,name,args):
            text = ('source: menu_food.txt The Wandering Kettle - Food Menu' if args['query']=='heading' else 'source: menu_food.txt Rice porridge.')
            return NS(is_error=False,content=[NS(text=text)])
    decisions=iter([response(name='search',args={'query':'heading'}),response(content='Food [menu_food.txt].'),response(name='search',args={'query':'items'}),response(content='Rice porridge [menu_food.txt].')])
    histories=[]
    def chat(**kw): histories.append(list(kw['messages'])); return next(decisions)
    answer=asyncio.run(run_agent(Menu(),'What food is available?',chat=chat,trace=lambda _:None))
    assert answer == 'Rice porridge [menu_food.txt].'
    assert any('specific food items' in m.get('content','') for m in histories[2])

def test_uncertainty_wording_is_not_permission_and_missing_topics_are_rejected():
    from client.react_agent import check_candidate
    evidence=['source: faq.txt Dogs are welcome.', 'source: menu_food.txt Rice porridge.', 'source: allergens.txt Nuts have cross-contact risk.']
    question='Can my cat visit, what food and allergy information?'
    animal_only='There is no mention of whether cats are permitted [faq.txt]. Therefore cats are unconfirmed [faq.txt].'
    error,_=check_candidate(animal_only,question,evidence,{'faq.txt','menu_food.txt','allergens.txt'})
    assert 'omits' in error
    complete=animal_only+' Food includes rice porridge [menu_food.txt]. Nuts have cross-contact risk [allergens.txt].'
    error,_=check_candidate(complete,question,evidence,{'faq.txt','menu_food.txt','allergens.txt'})
    assert not error

def test_cannot_confirm_allowed_is_uncertainty_not_permission():
    from client.react_agent import check_candidate
    evidence=['source: faq.txt Dogs are welcome.', 'source: menu_food.txt Rice porridge.', 'source: allergens.txt Nuts have cross-contact risk.']
    answer=('The cat policy is not explicitly mentioned; it cannot be confirmed whether cats are allowed [faq.txt]. '
            'Food includes rice porridge [menu_food.txt]. Nuts have cross-contact risk [allergens.txt].')
    error,_=check_candidate(answer,'Can my cat visit, and what food and allergy information?',evidence,{'faq.txt','menu_food.txt','allergens.txt'})
    assert not error
    error,_=check_candidate('Cats are allowed [faq.txt]. Food includes rice porridge [menu_food.txt]. Nuts are a risk [allergens.txt].','Can my cat visit, and what food and allergy information?',evidence,{'faq.txt','menu_food.txt','allergens.txt'})
    assert error

def test_actual_qualified_cat_policy_response():
    from client.react_agent import check_candidate
    evidence=['source: faq.txt Dogs are welcome on the small terrace.']
    question='Can I bring my cat?'
    answer='The documents mention that dogs are welcome on the small terrace at the top of the stairs but do not specify whether cats are allowed [faq.txt]. You may want to contact the café directly for confirmation.'
    assert not check_candidate(answer,question,evidence,set())[0]
    assert check_candidate('Cats are allowed on the terrace [faq.txt].',question,evidence,set())[0]


def test_cat_policy_uncertainty_variants():
    from client.react_agent import check_candidate
    evidence=['source: faq.txt Dogs are welcome on the terrace.']
    variants=['Cats are not mentioned in the policy [faq.txt].','The documents do not specify whether cats are allowed [faq.txt].','Cat permission cannot be confirmed [faq.txt].','The available information does not establish whether cats are permitted [faq.txt].']
    for answer in variants: assert not check_candidate(answer,'Can I bring my cat?',evidence,set())[0], answer
    assert check_candidate('Cats are allowed [faq.txt].','Can I bring my cat?',evidence,set())[0]


def test_uncertainty_does_not_hide_affirmative_permission():
    from client.react_agent import check_candidate
    answer='Cats are not mentioned, but cats are allowed [faq.txt].'
    assert check_candidate(answer, 'May I bring a cat?', ['source: faq.txt Dogs are welcome.'], set())[0]
