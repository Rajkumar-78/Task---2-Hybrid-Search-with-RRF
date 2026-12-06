from src.retrieval import Retrieval, hit_at_k, print_table

QUESTIONS = [
 ("What is the exact WFH policy code HR-WFH-2024?", "c01"),
 ("How many calendar days is the standard notice period?", "c02"),
 ("Which policy code covers paid sick leave LEAVE-SL-07?", "c04"),
 ("What is the annual leave entitlement of 18 days?", "c03"),
 ("What is the minimum password length of 12 characters?", "c08"),
 ("What expense amount INR 25,000 needs department head approval?", "c11"),
 ("Can staff work remotely for part of the week?", "c01"),
 ("How long must a confirmed employee work before leaving?", "c02"),
 ("What time off is available when an employee is unwell?", "c04"),
 ("Can workers change their daily start and finish times?", "c09"),
 ("What support helps employees pay for medical treatment?", "c10"),
 ("What time away from work is available to a new parent?", "c12"),
]

def rrf(rankings, k=60, weight=0.5):
    """Fuse ranked lists of integer chunk indexes. weight is BM25's share."""
    scores={}
    weights=[weight, 1.0-weight]
    for list_no, ranking in enumerate(rankings):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id]=scores.get(doc_id,0.0)+weights[list_no]/(k+rank)
    return [doc for doc,_ in sorted(scores.items(), key=lambda x:x[1], reverse=True)]

def evaluate(engine, weight):
    totals={"BM25":0,"Vector":0,"Hybrid":0}
    for q, expected in QUESTIONS:
        b=engine.bm25_search(q, len(engine.chunks))
        v=engine.vector_search(q, len(engine.chunks))
        h=rrf([b,v], weight=weight)[:3]
        totals["BM25"] += hit_at_k(b,expected,engine.chunks)
        totals["Vector"] += hit_at_k(v,expected,engine.chunks)
        totals["Hybrid"] += hit_at_k(h,expected,engine.chunks)
    return {k:v/len(QUESTIONS) for k,v in totals.items()}

def main():
    engine=Retrieval()
    print("Hit@3 comparison by BM25 weight")
    rows=[]
    for w in (0.3,0.5,0.7):
        m=evaluate(engine,w)
        rows.append((f"{w:.1f}",f"{m['BM25']:.2f}",f"{m['Vector']:.2f}",f"{m['Hybrid']:.2f}"))
    print_table(("BM25 weight","BM25","Vector","Hybrid"),rows)
    print("\nDefault: 0.5 gives equal influence to keyword and semantic rankings.")
    print("Choose 0.3 when paraphrase/semantic matches matter more; choose 0.7 when exact terms matter more.")
    print("Tune the weight using a representative labelled validation set, not this sample alone.")
if __name__ == "__main__": main()
