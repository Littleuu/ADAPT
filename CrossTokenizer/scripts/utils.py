from utils.build_graph import build_graph_edges, build_adj
from utils.dtw import build_cost_matrix, DTW, get_chunks
from utils.chunk_loss import chunk_loss
from utils.graph_alignment import align
from utils.graph_loss import graph_loss
from utils.hidden_state_alignment import Biprojector
import torch
from transformers import AutoTokenizer, AutoModel
from utils.hidden_state_alignment import Biprojector

def process_sequence(sentence, teacher_tokenizer, student_tokenizer, teacher_model, student_model):
    ids_T = teacher_tokenizer.encode(sentence, add_special_tokens=True)
    ids_S = student_tokenizer.encode(sentence, add_special_tokens=True)

    ids_T = torch.tensor([ids_T])
    ids_S = torch.tensor([ids_S])

    tokens_T = teacher_tokenizer.convert_ids_to_tokens(ids_T[0])
    tokens_S = student_tokenizer.convert_ids_to_tokens(ids_S[0])

    out_T = teacher_model(ids_T, output_hidden_states=True)
    out_S = student_model(ids_S, output_hidden_states=True)

    hidden_T = [h[0] for h in out_T.hidden_states]
    hidden_S = [h[0] for h in out_S.hidden_states]

    logits_T = out_T.logits[0]
    logits_S = out_S.logits[0]

    vocab_T = teacher_tokenizer.get_vocab()
    vocab_S = student_tokenizer.get_vocab()

    return tokens_T, tokens_S, hidden_T, hidden_S, logits_T, logits_S, vocab_T, vocab_S

def hidden_state_step(hidden_T, hidden_S):
    aligned_layers = []
    projector = Biprojector(d_s=hidden_S[0].size(-1), d_t=hidden_T[0].size(-1))

    loss, h_t_proj, h_s_proj = projector(hidden_S, hidden_T, aligned_layers)
    return loss, h_t_proj, h_s_proj

def DTW_step(token_T, token_S, hidden_T, hidden_S_proj, hidden_T_proj, hidden_S, logits_T, logits_S, vocab_T, vocab_S, alpha = 1.0, beta = 1.0):
    C = build_cost_matrix(token_T, token_S, hidden_T, hidden_S_proj, hidden_T_proj, hidden_S, alpha, beta)
    _, path = DTW(C)
    chunk_T, chunk_S = get_chunks(path)
    loss = chunk_loss(logits_T, logits_S, chunk_T,chunk_S, vocab_T, vocab_S)
    return loss

def Graph_step(tokens_T, tokens_S, logits_T, logits_S, vocmap_T, vocmap_S, k):
    token2id_T, seq_edges_T, logit_edges_T  = build_graph_edges(logits_T, tokens_T, k, vocmap_T)
    token2id_S, seq_edges_S, logit_edges_S = build_graph_edges(logits_S, tokens_S, k, vocmap_S)

    graph_edges_T = seq_edges_T + logit_edges_T
    graph_edges_S = seq_edges_S + logit_edges_S

    num_T = len(token2id_T)
    num_S = len(token2id_S)
    A_T = build_adj(graph_edges_T, num_T)
    A_S = build_adj(graph_edges_S, num_S)

    T = align(A_T, A_S, (1,2,3), 0.5, 6, 6)

    loss = graph_loss(logits_T, logits_S, A_T, A_S, vocmap_T, vocmap_S, token2id_T, token2id_S, T, tau = 1.0, eps = 1e-9, lambda_struc = 1.0)
    return loss


def main():
    teacher_name = ""
    student_name = ""

    teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_name)
    student_tokenizer = AutoTokenizer.from_pretrained(student_name)

    teacher_model = AutoModel.from_pretrained(teacher_name, output_hidden_states=True)
    student_model = AutoModel.from_pretrained(student_name, output_hidden_states=True)

    data = ""

    for sentence in data:
        tokens_T, tokens_S, hidden_T, hidden_S, logits_T, logits_S, vocab_T, vocab_S = process_sequence(sentence, teacher_tokenizer, student_tokenizer, teacher_model, student_model)
        hidden_loss, h_t_proj, h_s_proj = hidden_state_step(hidden_T, hidden_S)
        DTW_loss = DTW_step(tokens_T, tokens_S, hidden_T[-1], h_s_proj[-1], h_t_proj[-1], hidden_S[-1], logits_T, logits_S, vocab_T, vocab_S, alpha = 1.0, beta = 1.0)
        Graph_loss = Graph_step(tokens_T, tokens_S, logits_T, logits_S, vocab_T, vocab_S, k = 50)
