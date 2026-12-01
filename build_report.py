from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Preformatted
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from pathlib import Path
out=Path('assignment_report_draft.pdf')
styles=getSampleStyleSheet(); styles['Normal'].fontSize=10; styles['Normal'].leading=14; styles['Title'].fontSize=17; styles['Title'].leading=21
styles['Heading2'].fontSize=12; styles['Heading2'].spaceBefore=9
story=[]
def title(s): story.append(Paragraph(s,styles['Title']))
def h(s): story.append(Paragraph(s,styles['Heading2']))
def p(s): story.append(Paragraph(s,styles['Normal'])); story.append(Spacer(1,6))
def code(s): story.append(Preformatted(s,styles['Code'])); story.append(Spacer(1,6))
title('Knowledge Assistant for The Wandering Kettle')
p('<b>Draft report - live evidence pending.</b> This implementation extends the referenced starter project with section-level retrieval and an explicit iterative agent. The required live retrieval, MCP, and model traces have not yet been obtained. The observations below distinguish source inspection and simulated tests from actual end-to-end results.')
h('Part A  Retrieval architecture')
p('The starter reads seven UTF-8 text files. Its E5 embedding function converts each file, prefixed with passage:, into a vector. ChromaDB stores vectors and document identifiers; a query, prefixed with query:, becomes a vector in the same space. Similarity search ranks vectors by distance, and top K limits the returned candidates. A smaller distance indicates greater similarity under the collection metric, not a probability of truth. Relevant results can still be missing or wrong.')
p('The original baseline indexes one file per item. The extension adds a separate section collection split at uppercase headings, with source filename and section number metadata. The MCP search tool returns sections; the full-file collection remains available for comparison and direct document lookup. Smaller sections can reduce irrelevant context, but may split information that belongs together. The comparison script prints the top three results and excerpts for five questions. A source hit is only a coarse measure; the passages must be judged individually.')
p('Semantic search can relate “Can my dog sit outdoors?” to the source statement about dogs on the terrace, even though the wording differs. This illustrates the purpose of embeddings; this specific ranking remains to be verified by a live run.')
story.append(PageBreak())
h('Part B  MCP protocol and tools')
p('The client starts the server over standard input and output. It sends initialize with protocol version and capabilities, receives the server version and capabilities, then sends notifications/initialized. tools/list discovers names, descriptions, and input schemas. tools/call passes a selected name and arguments and receives content or an error. MCP standardizes discovery and invocation; it does not itself embed or search documents. The starter server is src/server/main.py and the client is src/client/main.py. Its tools include search, list_documents, and get_document.')
p('The following is an illustrative sanitized JSON-RPC exchange, not a captured run:')
code('{"jsonrpc":"2.0","id":4,"method":"tools/call",\n "params":{"name":"search","arguments":\n {"query":"dog terrace","top_k":1}}}\n{"jsonrpc":"2.0","id":4,"result":{"content":\n [{"type":"text","text":"[source passage]"}]}}')
p('The client sends the request, the server validates and dispatches it, search queries Chroma, and the response travels back to the client. Actual result text and IDs must be captured with steps/02_mcp_raw.py or steps/03_mcp_sdk.py.')
h('Part C  LLM and RAG')
p('The one-shot workflow sends the question and discovered tool definitions to Ollama. The model may select a tool; the client invokes it over MCP, then sends the returned context to the model to produce an answer. A model can choose no tool or invent unsupported claims, so missing-information handling must be tested. A useful negative test is “What is the owner’s phone number?” The supplied documents do not establish that number. The extension directs the model to cite sources and say when information is unavailable, but a prompt alone is not a guarantee.')
story.append(PageBreak())
h('Part D  Iterative agent')
p('The new Python loop obtains tool schemas from MCP and sends them with the accumulated conversation to Ollama. Each iteration accepts a final answer or an action. The application validates the name and JSON Schema arguments, invokes the selected MCP tool, and appends the result as an observation. It catches invalid requests and tool failures, rejects an answer before any successful tool result, and stops safely at a fixed maximum iteration count. Unlike one-shot tool calling, the next model decision can use earlier observations to request further information. It may still stop prematurely or repeat calls; tracking coverage and detecting repetitions would improve it.')
p('For the challenge, faq.txt says dogs are welcome on the terrace and assistance animals anywhere; it does not establish a general cat policy. menu_food.txt lists rice porridge and a roasted vegetable and hummus sandwich among other choices. allergens.txt says the kitchen shares preparation surfaces, cannot promise trace-free items, and asks customers to tell staff before ordering. A grounded answer should explicitly leave cat access unconfirmed and advise asking staff about allergies.')
p('<b>Verification performed:</b> three isolated tests using a simulated model and MCP session passed: repeated tool calls preserve observations; unknown tools reach the iteration limit without execution; malformed arguments are not executed. These tests validate control flow, not the real model, embeddings, or MCP transport.')
p('<b>Remaining required evidence:</b> Run the five retrieval comparisons and assess relevance; capture raw and SDK exchanges; run five LLM questions and an absent-information question; capture a real challenge trace of at least three iterations and a final answer; record the required video. The initial embedding download stalled in the present environment. No comparison scores or live trace are claimed here.')
p('Source: t-ishii66, MCP RAG from scratch, https://github.com/t-ishii66/mcp-rag-from-scratch. See ASSIGNMENT_RUN_GUIDE.md for setup, commands, and a demonstration checklist.')
def footer(c,d):
 c.setFont('Helvetica',9); c.setFillColor(colors.grey); c.drawRightString(7.8*inch,0.5*inch,str(d.page))
SimpleDocTemplate(str(out),pagesize=letter,leftMargin=0.8*inch,rightMargin=0.8*inch,topMargin=0.7*inch,bottomMargin=0.7*inch).build(story,onFirstPage=footer,onLaterPages=footer)
print(out.resolve())
