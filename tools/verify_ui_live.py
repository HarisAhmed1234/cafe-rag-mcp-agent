import asyncio
from client.ui_backend import execute, inspect_backend
async def main():
    print('DIAGNOSTICS', await inspect_backend(), flush=True)
    for mode in ('One-Shot RAG','Iterative ReAct Agent'):
        print('MODE',mode,flush=True)
        result=await execute(mode,'What time does the cafe close on Friday?')
        print('STATUS',result['status'],'ANSWER',result['answer'],flush=True)
        print('TRACE',*result['events'],sep='\n',flush=True)
asyncio.run(main())
