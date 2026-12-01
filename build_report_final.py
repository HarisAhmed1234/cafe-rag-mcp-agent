from pathlib import Path
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Preformatted, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch

styles=getSampleStyleSheet()
styles['Title'].fontSize=17; styles['Title'].leading=20
styles['Normal'].fontSize=10; styles['Normal'].leading=13
styles['Heading2'].fontSize=12; styles['Heading2'].spaceBefore=8
styles['Code'].fontSize=8; styles['Code'].leading=10
story=[]
def title(t): story.append(Paragraph(t,styles['Title']))
def h(t): story.append(Paragraph(t,styles['Heading2']))
def p(t): story.append(Paragraph(t,styles['Normal'])); story.append(Spacer(1,5))
def code(t): story.append(Preformatted(t,styles['Code'])); story.append(Spacer(1,5))
def page(): story.append(PageBreak())

title('Knowledge Assistant for The Wandering Kettle')
p('This project extends the supplied MCP and RAG walkthrough with section retrieval and an explicit Python agent. The results below are from real executions using E5 embeddings, ChromaDB, MCP SDK 2.3.0 and the locally installed Ollama qwen3:14b. Evidence files in the repository contain the full terminal output.')
h('Part A  Vector search and retrieval improvement')
p('The loader reads seven UTF-8 files. The multilingual E5 model embeds documents with a passage: prefix and questions with query:. ChromaDB stores the vectors and source metadata and ranks results by vector distance. Top K controls how many results are returned, not whether they are true or relevant. The tested collection reported cosine distance: the result 0.197145 matched a manual calculation. It stored 384-dimensional vectors.')
p('The baseline stores one file per item. The extension also stores 42 heading-based sections, each with source and section metadata, and serves those sections through search. In five diagnostic queries the expected file ranked first in 3/5 baseline cases and 4/5 section cases. Both approaches placed it in the top three in 4/5 cases. This tiny set is not a benchmark; source presence alone does not establish answer quality.')
data=[['Question','Whole file: top source','Section: top source'],['Friday closing','menu_drinks (hours rank 3)','hours_access'],['Dog outdoors','faq','faq'],['Plant based food','allergens','allergens'],['Croissant cost','menu_food','menu_food'],['Wheelchair access','menu_drinks','story']]
t=Table(data,colWidths=[150,200,170],repeatRows=1); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5ebf1')),('GRID',(0,0),(-1,-1),0.4,colors.lightgrey),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),9),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),5)])); story.append(t); story.append(Spacer(1,6))
p('The wheelchair query missed the directions file in both top-three lists; the source mentions stairs but does not establish wheelchair accessibility. Sectioning improved the hours rank and reduced context size, but also retrieved irrelevant or heading-only sections. In the original example, “warm”, “freezing” and “outside” were absent from the top drink document, showing a semantic match beyond literal keywords. See evidence/03-retrieval-comparison.txt for all returned text and distances.')
page()
h('Part B  MCP discovery and invocation')
p('The raw client starts src/server/main.py over stdio. It sends initialize with a protocol version and client capabilities; the server returns its capabilities and agreed version, then the client sends notifications/initialized. tools/list discovers tool descriptions and input schemas. tools/call asks the server to execute a named tool and returns typed content or an error. MCP standardizes this exchange; the Chroma and E5 code behind search performs the actual retrieval.')
p('The real raw and SDK runs discovered search, list_documents and get_document. The following sanitized excerpt is from the actual raw exchange; the text is shortened with an ellipsis for space:')
code('{"jsonrpc":"2.0","id":3,"method":"tools/call",\n "params":{"name":"search","arguments":\n {"query":"can I bring a dog","top_k":1}}}\n{"jsonrpc":"2.0","id":3,"result":{"content":[\n {"type":"text","text":"[1] source: faq.txt ...\n Dogs are welcome on the small terrace ..."}],\n "isError":false, ...}}')
p('The id links the response to the request. The server ran the search, returned the animal passage, and the client read the content. The SDK run independently initialized, discovered the same three tools and successfully invoked search. Full terminal evidence: evidence/04-mcp-raw.txt and evidence/05-mcp-sdk.txt.')
h('Part C  LLM and RAG')
p('The one-shot flow is: user question, model tool decision, application MCP call, returned context, model answer. In the starter example the model chose search for dogs and correctly stated the terrace rule and assistance-animal exception. In a six-question run, five searches produced supported answers for Friday closing (22:00), the vegetable sandwich ($5.60), oat and soy milk, dogs on the terrace, and Wi-Fi/password location. See evidence/06-rag-example.txt and evidence/07-live-rag-questions.txt.')
p('In the earlier owner-phone test the model skipped retrieval. The revised client now performs MCP search before answering when the model calls no content tool; the real rerun returned “not found in the retrieved material.” A separate scan of seven files found no phone-related terms. Top-K retrieval alone cannot prove absence from the entire corpus. See evidence/13-phone-grounded.txt and evidence/15-rag-regression.txt.')
page()
h('Part D  Iterative agent and observations')
p('The application calls the model with available MCP schemas and accumulated messages. A model decision is followed by one application-executed action and a tool observation added to history; the next decision can request more evidence or answer. This differs from the original one-shot client, which performs at most one selected tool call before generation. The loop validates tool names and argument schemas, returns errors as observations, and has a maximum-iteration safe stop.')
p('The first real challenge run exposed a failure: the model inferred cat permission from a dog policy and attached an unsupported bread detail. The application now defers an answer when requested food or allergy coverage is missing, and requires specific allergy details. These filename and keyword checks are heuristics, not semantic proof. When a requested animal is absent from observations, the application checks the candidate for uncertainty and real citations, then asks a separate model review to assess support. A failed check is returned as a corrective observation; after bounded retries the application falls back safely to retrieved excerpts.')
p('<b>Actual trace from interrupted run 31:</b>')
code('1  search: can I bring a cat - unrelated FAQ results.\n2  Final deferred: food and allergy coverage missing.\n3-5  Search: outside seating, food options, allergies.\n6  Final deferred: no FAQ animal-policy passage.\n7  list_documents returned seven filenames.\n8  get_document: faq.txt returned the full animal policy.')
p('The earlier completed run in evidence/29-live-react-final.txt ended in a safe excerpt fallback after repeated rejections. Later guard changes passed focused tests, but have not yet been verified in a fresh live challenge. Earlier review calls produced false acceptances and false rejections; model review is not proof of entailment.')
p('The model can still stop early, choose weak results or invent details. The coverage guard only checks a few topic patterns and cannot verify all claims; source-level entailment checks, broader evaluation and human review would be needed. A separate simple agent run searched Friday hours and stopped with the cited 22:00 answer. Simulated tests exercise history, revision, limits, failures and forced retrieval; real MCP integration tests use an actual subprocess. The latest full suite passed 39 tests; evidence/35-final-suite.txt records the run.')
p('Source project: https://github.com/t-ishii66/mcp-rag-from-scratch. See VERIFICATION_MATRIX.md and ASSIGNMENT_RUN_GUIDE.md for mappings and reproduction. The required screen-recorded video has not been recorded.')

def footer(c,d):
 c.setFont('Helvetica',9); c.setFillColor(colors.grey); c.drawRightString(7.8*inch,0.45*inch,str(d.page))
SimpleDocTemplate('assignment_report.pdf', pagesize=letter,leftMargin=.68*inch,rightMargin=.68*inch,topMargin=.56*inch,bottomMargin=.58*inch).build(story,onFirstPage=footer,onLaterPages=footer)
