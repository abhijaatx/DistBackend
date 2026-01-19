# # # import re
# # # import os
# # # import torch
# # # import spacy
# # # import pytextrank
# # # from typing import List
# # # from sentence_transformers import CrossEncoder, SentenceTransformer, util
# # # from transformers import (
# # #     T5Tokenizer, 
# # #     T5ForConditionalGeneration, 
# # #     AutoTokenizer, 
# # #     AutoModelForSeq2SeqLM,
# # #     AutoModelForQuestionAnswering,  
# # #     LogitsProcessor, 
# # #     LogitsProcessorList
# # # )
# # # from app.schemas.request import GeneratedQuestion, AnswerOption


# # # # --- 0. CUSTOM PROCESSOR FOR "WORD BAN" LOGIC ---
# # # class DistractorConstraintProcessor(LogitsProcessor):
# # #     def __init__(self, answer_ids, tokenizer):
# # #         self.answer_ids = answer_ids
# # #         self.tokenizer = tokenizer
# # #         self.answer_ids_list = list(answer_ids)

# # #     def __call__(self, input_ids, scores):
# # #         for word_id in self.answer_ids_list:
# # #             scores[:, word_id] = -float("inf")
# # #         return scores

# # # class QuestionGeneratorService:
# # #     def __init__(self):
# # #         print("⏳ Loading AI Models... (Optimized for Mac/MPS)")
        

# # #         if torch.backends.mps.is_available():
# # #             self.device = "mps"
# # #             print("🍎 Apple Silicon GPU Detected (MPS) - Enabling High Precision Mode")
# # #         elif torch.cuda.is_available():
# # #             self.device = "cuda"
# # #             print("🟢 NVIDIA GPU Detected (CUDA)")
# # #         else:
# # #             self.device = "cpu"
# # #             print("⚠️ No GPU detected. Running on CPU (will be slow).")

# # #         # A. Extraction Models
# # #         try:
# # #             self.nlp = spacy.load("en_core_web_sm")
# # #         except OSError:
# # #             from spacy.cli import download
# # #             download("en_core_web_sm")
# # #             self.nlp = spacy.load("en_core_web_sm")
        
# # #         self.nlp.add_pipe("textrank")
# # #         self.validator_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# # #         # B. Question Generation Model
# # #         qg_model_name = "valhalla/t5-base-qg-hl"
# # #         self.qg_tokenizer = AutoTokenizer.from_pretrained(qg_model_name)
        
# # #         self.qg_model = AutoModelForSeq2SeqLM.from_pretrained(
# # #             qg_model_name, 
# # #             dtype=torch.float32
# # #         ).to(self.device)

# # #         # C. Filter Model
# # #         self.filter_model = SentenceTransformer('all-MiniLM-L6-v2')

# # #         # D. Consistency Validator Model (QA)
# # #         qa_model_name = "deepset/roberta-base-squad2"
# # #         self.qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
# # #         self.qa_model = AutoModelForQuestionAnswering.from_pretrained(
# # #             qa_model_name,
# # #             dtype=torch.float32
# # #         ).to(self.device)

# # #         # E. Distractor Generation Model
# # #         dg_path = os.path.join(os.getcwd(), "models", "distractor_model")
        
# # #         self.dg_model = None
# # #         self.dg_tokenizer = None

# # #         if os.path.exists(dg_path):
# # #             try:
# # #                 self.dg_tokenizer = T5Tokenizer.from_pretrained(dg_path)
# # #                 self.dg_model = T5ForConditionalGeneration.from_pretrained(
# # #                     dg_path, 
# # #                     use_safetensors=True,
# # #                     dtype=torch.float32
# # #                 ).to(self.device)
# # #                 print("✅ Custom Distractor Model Loaded (Float32 Mode)!")
# # #             except Exception as e:
# # #                 print(f"⚠️ Failed to load Custom DG Model: {e}")
# # #         else:
# # #             print(f"⚠️ Warning: Custom model not found at {dg_path}. Distractors will be skipped.")

# # #         print(f"✅ All Systems Ready on {self.device}.")

# # #     # --- 2. CLEANING & NORMALIZATION HELPER ---

# # #     def _normalize_text(self, text):
# # #         text = re.sub(r'\s?[\(\[]\d+[\)\]]', '', text)
# # #         text = text.strip(" .,;:-")
# # #         return " ".join(text.lower().split())

# # #     def _detect_domain(self, text):
# # #         citations = len(re.findall(r'\(\w+ et al., \d{4}\)', text)) + \
# # #                     len(re.findall(r'\[\d+\]', text))
# # #         if citations > 1: return "SCIENCE"

# # #         if len(re.findall(r'^\d+\.\s+[A-Z]', text, re.MULTILINE)) > 2:
# # #             return "INSTRUCTIONAL"

# # #         if len(re.findall(r'^[A-Z][a-z]+:', text, re.MULTILINE)) > 2:
# # #             return "DIALOGUE"

# # #         return "STORY"

# # #     def _clean_text(self, text, domain):
# # #         if domain == "SCIENCE":
# # #             text = re.sub(r'\[[\d,\s]+\]', '', text)
# # #             text = re.sub(r'\([A-Za-z\s]+,?\s?\d{4}\)', '', text)
# # #             text = re.sub(r'\bet al\.?', '', text)
# # #         return re.sub(r'\s+', ' ', text).strip()

# # #     # --- 3. CANDIDATE EXTRACTION ---

# # #     def _get_candidates(self, doc, domain):
# # #         candidates = []
# # #         seen = set()
# # #         ignore_verbs = {"report", "suggest", "find", "demonstrate"} if domain == "SCIENCE" else set()

# # #         # --- 1. Intelligent Phrase Merging ---
# # #         spans = list(doc.noun_chunks)
# # #         merged_spans = []
# # #         processed_indices = set()

# # #         for i in range(len(spans) - 1):
# # #             if i in processed_indices: continue

# # #             chunk = spans[i]
# # #             next_chunk = spans[i+1]

# # #             # Check the tokens strictly between these two chunks
# # #             gap_tokens = doc[chunk.end : next_chunk.start]
            
# # #             # If the gap is exactly one word and that word is 'of'
# # #             if len(gap_tokens) == 1 and gap_tokens[0].text.lower() == "of":
# # #                 merged_span = doc[chunk.start : next_chunk.end]
# # #                 clean = merged_span.text.strip()
# # #                 candidates.append({"answer": clean, "start": merged_span.start_char, "end": merged_span.end_char})
# # #                 seen.add(clean)
# # #                 processed_indices.add(i)
# # #                 processed_indices.add(i+1)

# # #         # --- 2. Standard Noun Chunks (Fallback) ---
# # #         for i, chunk in enumerate(doc.noun_chunks):
# # #             if i in processed_indices: continue

# # #             clean = chunk.text.strip()
# # #             if len(clean) < 3 or chunk.root.pos_ == "PRON": continue
# # #             if clean.lower() in ["i", "he", "she", "it", "they", "we", "you"]: continue
            
# # #             is_substring = any(clean in existing['answer'] for existing in candidates)
            
# # #             if clean not in seen and not is_substring:
# # #                 candidates.append({"answer": clean, "start": chunk.start_char, "end": chunk.end_char})
# # #                 seen.add(clean)

# # #         # --- 3. Named Entities ---
# # #         for ent in doc.ents:
# # #             if ent.label_ == "PERSON" and domain == "SCIENCE":
# # #                 if ent.root.head.lemma_ in ignore_verbs: continue
            
# # #             if domain == "INSTRUCTIONAL" and ent.label_ == "CARDINAL":
# # #                 continue

# # #             if ent.text not in seen:
# # #                 is_substring = any(ent.text in existing['answer'] for existing in candidates)
# # #                 if not is_substring:
# # #                     candidates.append({"answer": ent.text, "start": ent.start_char, "end": ent.end_char})
# # #                     seen.add(ent.text)

# # #         return candidates
        
# # #     def _rank_candidates(self, candidates, doc):
# # #         if not candidates: return []
# # #         pairs = [[doc.char_span(c['start'], c['end']).sent.text, c['answer']] for c in candidates]
# # #         scores = self.validator_model.predict(pairs)

# # #         for i, c in enumerate(candidates): c['score'] = float(scores[i])

# # #         sorted_cands = sorted(candidates, key=lambda x: x['score'], reverse=True)
# # #         final, roots = [], set()
# # #         for c in sorted_cands:
# # #             root = c['answer'].lower().split()[-1]
# # #             if root not in roots:
# # #                 final.append(c)
# # #                 roots.add(root)

# # #         return final

# # #     # --- 4. GENERATION, VALIDATION & DEDUPLICATION LOGIC ---

# # #     def _generate_question_text(self, answer, context):
# # #         hl_context = context.replace(answer, f"<hl> {answer} <hl>")
# # #         inputs = self.qg_tokenizer(f"generate question: {hl_context}", return_tensors="pt", max_length=512, truncation=True).to(self.device)
        
# # #         with torch.no_grad():
# # #             out = self.qg_model.generate(**inputs, max_length=64)
            
# # #         return self.qg_tokenizer.decode(out[0], skip_special_tokens=True)

# # #     def _validate_question_answer(self, question, original_answer, context):
# # #         """
# # #         Round-Trip Consistency Check:
# # #         Uses a separate QA model to answer the generated question based on the context.
# # #         If the predicted answer matches the original answer, the question is valid.
# # #         """
# # #         inputs = self.qa_tokenizer(
# # #             question, 
# # #             context, 
# # #             return_tensors="pt", 
# # #             truncation=True, 
# # #             max_length=512
# # #         ).to(self.device)

# # #         with torch.no_grad():
# # #             outputs = self.qa_model(**inputs)
        
# # #         start_idx = torch.argmax(outputs.start_logits)
# # #         end_idx = torch.argmax(outputs.end_logits)
        
# # #         if start_idx > end_idx:
# # #             return False

# # #         pred_tokens = inputs.input_ids[0][start_idx : end_idx + 1]
# # #         predicted_answer = self.qa_tokenizer.decode(pred_tokens, skip_special_tokens=True)

# # #         # Compare using semantic similarity (0.7 threshold)
# # #         embeddings = self.filter_model.encode([original_answer, predicted_answer], convert_to_tensor=True)
# # #         similarity = util.cos_sim(embeddings[0], embeddings[1]).item()

# # #         return similarity > 0.7

# # #     def _generate_distractor_list(self, answer, question, context):
# # #         if not self.dg_model: return []
        
# # #         # 1. SMART TOKEN BANNING
# # #         answer_tokens = self.dg_tokenizer.encode(answer, add_special_tokens=False)
# # #         banned_ids = set(answer_tokens)
        
# # #         for token in answer_tokens:
# # #             decoded = self.dg_tokenizer.decode([token])
# # #             spaced_token = self.dg_tokenizer.encode(" " + decoded, add_special_tokens=False)
# # #             if spaced_token:
# # #                 banned_ids.update(spaced_token)
        
# # #         final_banned_ids = [tid for tid in banned_ids if tid > 100]

# # #         # 2. INPUT PREP (MPS SAFE)
# # #         input_text = f"generate distractor: {question} answer: {answer} context: {context}"
# # #         inputs = self.dg_tokenizer(
# # #             input_text, 
# # #             return_tensors="pt", 
# # #             max_length=512, 
# # #             truncation=True
# # #         ).to(self.device)

# # #         # 3. GENERATION (Sampling enabled to fix Group-Beam-Search error)
# # #         num_targets = 15
        
# # #         with torch.no_grad():
# # #             outputs = self.dg_model.generate(
# # #                 **inputs,
# # #                 max_new_tokens=64,
# # #                 do_sample=True,         
# # #                 temperature=0.9,
# # #                 top_p=0.95,
# # #                 num_return_sequences=num_targets,
# # #                 repetition_penalty=2.5,
# # #                 logits_processor=LogitsProcessorList([
# # #                     DistractorConstraintProcessor(final_banned_ids, self.dg_tokenizer)
# # #                 ]),
# # #                 early_stopping=True
# # #             )

# # #         # 4. DECODE
# # #         candidates = []
# # #         seen_norm = set()
# # #         seen_norm.add(self._normalize_text(answer))

# # #         for output in outputs:
# # #             raw = self.dg_tokenizer.decode(output, skip_special_tokens=True).strip()
# # #             norm = self._normalize_text(raw)

# # #             if len(raw) < 2: continue
# # #             if norm in seen_norm: continue
# # #             if any(norm in s for s in seen_norm): continue

# # #             candidates.append(raw)
# # #             seen_norm.add(norm)

# # #         return self._filter_distractors(answer, candidates)[:3]

# # #     def _filter_distractors(self, answer, candidates):
# # #         if not candidates: return []
# # #         approved = []

# # #         ans_emb = self.filter_model.encode(answer, convert_to_tensor=True)
# # #         cand_embs = self.filter_model.encode(candidates, convert_to_tensor=True)
# # #         scores = util.cos_sim(ans_emb, cand_embs)[0]

# # #         for i, dist in enumerate(candidates):
# # #             score = scores[i].item()
# # #             a_words = set(self._normalize_text(answer).split())
# # #             d_words = set(self._normalize_text(dist).split())
# # #             overlap = len(a_words.intersection(d_words)) / len(a_words) if a_words else 0

# # #             # Filter out if too semantically similar (synonym) or too much word overlap
# # #             if score < 0.85 and overlap < 0.60:
# # #                 approved.append(dist)

# # #         return approved

# # #     # --- 5. MAIN PIPELINE EXECUTION ---

# # #     async def generate_questions(self, text: str, count: int, difficulty: str) -> List[GeneratedQuestion]:
# # #         domain = self._detect_domain(text)
# # #         print(f"\n🧠 Domain Detected: {domain}")
        
# # #         clean = self._clean_text(text, domain)
# # #         doc = self.nlp(clean)

# # #         print("⛏️ Extracting...")
        
# # #         raw = self._get_candidates(doc, domain)
# # #         all_valid = self._rank_candidates(raw, doc)
        
# # #         best_cands = [c for c in all_valid if c['score'] > 0.1]
        
# # #         if len(best_cands) < count:
# # #             print(f"⚠️ Strict filter found only {len(best_cands)} candidates. Relaxing threshold to 0.04...")
# # #             best_cands = [c for c in all_valid if c['score'] > 0.04]
        
# # #         if len(best_cands) < count:
# # #              print(f"⚠️ Still low. Taking top {count} candidates regardless of score.")
# # #              best_cands = all_valid[:count]

# # #         print(f"✅ Processing {len(best_cands)} candidates...")

# # #         final_questions = []

# # #         for c in best_cands:
# # #             if len(final_questions) >= count:
# # #                 break
                
# # #             try:
# # #                 sent = doc.char_span(c['start'], c['end']).sent.text
# # #                 question_text = self._generate_question_text(c['answer'], sent)
                
# # #                 # --- NEW: VALIDATION STEP ---
# # #                 # Check if the question is answerable
# # #                 is_valid = self._validate_question_answer(question_text, c['answer'], sent)
# # #                 if not is_valid:
# # #                     print(f"🗑️ Discarding bad question: {question_text}")
# # #                     continue
# # #                 # ----------------------------

# # #                 if not self.dg_model:
# # #                     print("⚠️ DG Model not loaded. Skipping.")
# # #                     continue
                    
# # #                 distractors = self._generate_distractor_list(c['answer'], question_text, sent)

# # #                 # Post-processing checks
# # #                 if len(distractors) == 0: continue
# # #                 if len(distractors) == 2: distractors.append("None of these")
# # #                 if len(distractors) < 2 and "None of these" not in distractors: continue

# # #                 answer_objs = [AnswerOption(answer=c['answer'], correct=True)]
                
# # #                 if distractors:
# # #                     ans_emb = self.filter_model.encode(c['answer'], convert_to_tensor=True)
# # #                     dist_embs = self.filter_model.encode(distractors, convert_to_tensor=True)
                    
# # #                     if len(distractors) == 1:
# # #                         sim_scores = [util.cos_sim(ans_emb, dist_embs)[0].item()]
# # #                     else:
# # #                         sim_scores = util.cos_sim(ans_emb, dist_embs)[0].tolist()

# # #                     for i, dist in enumerate(distractors):
# # #                          answer_objs.append(AnswerOption(
# # #                              answer=dist, 
# # #                              correct=False, 
# # #                              similarity=round(sim_scores[i], 2) if i < len(sim_scores) else 0.0
# # #                          ))

# # #                 final_questions.append(GeneratedQuestion(
# # #                     question=question_text,
# # #                     answers=answer_objs
# # #                 ))
                
# # #             except Exception as e:
# # #                 print(f"Skipping candidate due to error: {e}")
# # #                 continue
        
# # #         print(f"✅ Generated {len(final_questions)} questions.")
# # #         return final_questions

# # # generator_service = QuestionGeneratorService()

# # import re
# # import os
# # import torch
# # import spacy
# # import pytextrank
# # from typing import List
# # from sentence_transformers import CrossEncoder, SentenceTransformer, util
# # from transformers import (
# #     T5Tokenizer, 
# #     T5ForConditionalGeneration, 
# #     AutoTokenizer, 
# #     AutoModelForSeq2SeqLM,
# #     AutoModelForQuestionAnswering,  
# #     LogitsProcessor, 
# #     LogitsProcessorList
# # )
# # from app.schemas.request import GeneratedQuestion, AnswerOption

# # # --- 0. OPTIMIZED CUSTOM PROCESSOR ---
# # class VectorizedDistractorProcessor(LogitsProcessor):
# #     def __init__(self, banned_token_ids: List[int], device):
# #         # Move list to a Tensor on the GPU once during initialization
# #         self.banned_mask = torch.tensor(banned_token_ids, device=device, dtype=torch.long)

# #     def __call__(self, input_ids, scores):
# #         # Vectorized operation: extremely fast compared to looping
# #         scores.index_fill_(1, self.banned_mask, -float("inf"))
# #         return scores

# # class QuestionGeneratorService:
# #     def __init__(self):
# #         print("⏳ Loading AI Models... (Optimized for Mac/MPS)")

# #         # 1. Device & Precision Selection
# #         if torch.backends.mps.is_available():
# #             self.device = "mps"
# #             self.dtype = torch.float16  # <-- HALF PRECISION (2x Speedup)
# #             print("🍎 Apple Silicon GPU Detected (MPS) - Using FP16 Mode")
# #         elif torch.cuda.is_available():
# #             self.device = "cuda"
# #             self.dtype = torch.float16
# #             print("🟢 NVIDIA GPU Detected (CUDA) - Using FP16 Mode")
# #         else:
# #             self.device = "cpu"
# #             self.dtype = torch.float32
# #             print("⚠️ No GPU detected. Running on CPU.")

# #         # A. Extraction Models (Keep Spacy on CPU for stability with textrank)
# #         try:
# #             self.nlp = spacy.load("en_core_web_sm", disable=['lemmatizer']) # Disable unused pipes
# #         except OSError:
# #             from spacy.cli import download
# #             download("en_core_web_sm")
# #             self.nlp = spacy.load("en_core_web_sm", disable=['lemmatizer'])
        
# #         self.nlp.add_pipe("textrank")
# #         # Validator model is small, float32 is fine, but we move to device
# #         self.validator_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device=self.device)

# #         # B. Question Generation Model
# #         qg_model_name = "valhalla/t5-base-qg-hl"
# #         self.qg_tokenizer = AutoTokenizer.from_pretrained(qg_model_name)
        
# #         self.qg_model = AutoModelForSeq2SeqLM.from_pretrained(
# #             qg_model_name, 
# #             torch_dtype=self.dtype # <-- Load in FP16
# #         ).to(self.device)

# #         # C. Filter Model
# #         self.filter_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
# #         self.filter_model.half() # <-- Convert to FP16

# #         # D. Consistency Validator Model (QA)
# #         qa_model_name = "deepset/roberta-base-squad2"
# #         self.qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
# #         self.qa_model = AutoModelForQuestionAnswering.from_pretrained(
# #             qa_model_name,
# #             torch_dtype=self.dtype # <-- Load in FP16
# #         ).to(self.device)

# #         # E. Distractor Generation Model
# #         dg_path = os.path.join(os.getcwd(), "models", "distractor_model")
        
# #         self.dg_model = None
# #         self.dg_tokenizer = None

# #         if os.path.exists(dg_path):
# #             try:
# #                 self.dg_tokenizer = T5Tokenizer.from_pretrained(dg_path)
# #                 self.dg_model = T5ForConditionalGeneration.from_pretrained(
# #                     dg_path, 
# #                     use_safetensors=True,
# #                     torch_dtype=self.dtype # <-- Load in FP16
# #                 ).to(self.device)
# #                 print("✅ Custom Distractor Model Loaded (FP16 Mode)!")
# #             except Exception as e:
# #                 print(f"⚠️ Failed to load Custom DG Model: {e}")
# #         else:
# #             print(f"⚠️ Warning: Custom model not found at {dg_path}. Distractors will be skipped.")

# #         print(f"✅ All Systems Ready on {self.device}.")

# #     # --- 2. CLEANING & NORMALIZATION HELPER ---

# #     def _normalize_text(self, text):
# #         text = re.sub(r'\s?[\(\[]\d+[\)\]]', '', text)
# #         text = text.strip(" .,;:-")
# #         return " ".join(text.lower().split())

# #     def _detect_domain(self, text):
# #         citations = len(re.findall(r'\(\w+ et al., \d{4}\)', text)) + \
# #                     len(re.findall(r'\[\d+\]', text))
# #         if citations > 1: return "SCIENCE"

# #         if len(re.findall(r'^\d+\.\s+[A-Z]', text, re.MULTILINE)) > 2:
# #             return "INSTRUCTIONAL"

# #         if len(re.findall(r'^[A-Z][a-z]+:', text, re.MULTILINE)) > 2:
# #             return "DIALOGUE"

# #         return "STORY"

# #     def _clean_text(self, text, domain):
# #         if domain == "SCIENCE":
# #             text = re.sub(r'\[[\d,\s]+\]', '', text)
# #             text = re.sub(r'\([A-Za-z\s]+,?\s?\d{4}\)', '', text)
# #             text = re.sub(r'\bet al\.?', '', text)
# #         return re.sub(r'\s+', ' ', text).strip()

# #     # --- 3. CANDIDATE EXTRACTION ---

# #     def _get_candidates(self, doc, domain):
# #         candidates = []
# #         seen = set()
# #         ignore_verbs = {"report", "suggest", "find", "demonstrate"} if domain == "SCIENCE" else set()

# #         # --- 1. Intelligent Phrase Merging ---
# #         spans = list(doc.noun_chunks)
# #         processed_indices = set()

# #         for i in range(len(spans) - 1):
# #             if i in processed_indices: continue

# #             chunk = spans[i]
# #             next_chunk = spans[i+1]
# #             gap_tokens = doc[chunk.end : next_chunk.start]
            
# #             if len(gap_tokens) == 1 and gap_tokens[0].text.lower() == "of":
# #                 merged_span = doc[chunk.start : next_chunk.end]
# #                 clean = merged_span.text.strip()
# #                 candidates.append({"answer": clean, "start": merged_span.start_char, "end": merged_span.end_char})
# #                 seen.add(clean)
# #                 processed_indices.add(i)
# #                 processed_indices.add(i+1)

# #         # --- 2. Standard Noun Chunks (Fallback) ---
# #         for i, chunk in enumerate(doc.noun_chunks):
# #             if i in processed_indices: continue

# #             clean = chunk.text.strip()
# #             if len(clean) < 3 or chunk.root.pos_ == "PRON": continue
# #             if clean.lower() in ["i", "he", "she", "it", "they", "we", "you"]: continue
            
# #             is_substring = any(clean in existing['answer'] for existing in candidates)
            
# #             if clean not in seen and not is_substring:
# #                 candidates.append({"answer": clean, "start": chunk.start_char, "end": chunk.end_char})
# #                 seen.add(clean)

# #         # --- 3. Named Entities ---
# #         for ent in doc.ents:
# #             if ent.label_ == "PERSON" and domain == "SCIENCE":
# #                 if ent.root.head.lemma_ in ignore_verbs: continue
            
# #             if domain == "INSTRUCTIONAL" and ent.label_ == "CARDINAL":
# #                 continue

# #             if ent.text not in seen:
# #                 is_substring = any(ent.text in existing['answer'] for existing in candidates)
# #                 if not is_substring:
# #                     candidates.append({"answer": ent.text, "start": ent.start_char, "end": ent.end_char})
# #                     seen.add(ent.text)

# #         return candidates
        
# #     def _rank_candidates(self, candidates, doc):
# #         if not candidates: return []
# #         pairs = [[doc.char_span(c['start'], c['end']).sent.text, c['answer']] for c in candidates]
        
# #         # Validator runs on GPU/MPS now
# #         scores = self.validator_model.predict(pairs)

# #         for i, c in enumerate(candidates): c['score'] = float(scores[i])

# #         sorted_cands = sorted(candidates, key=lambda x: x['score'], reverse=True)
# #         final, roots = [], set()
# #         for c in sorted_cands:
# #             root = c['answer'].lower().split()[-1]
# #             if root not in roots:
# #                 final.append(c)
# #                 roots.add(root)

# #         return final

# #     # --- 4. GENERATION, VALIDATION & DEDUPLICATION LOGIC ---

# #     def _generate_question_text(self, answer, context):
# #         hl_context = context.replace(answer, f"<hl> {answer} <hl>")
# #         inputs = self.qg_tokenizer(f"generate question: {hl_context}", return_tensors="pt", max_length=512, truncation=True).to(self.device)
        
# #         # Inference Mode is faster than no_grad()
# #         with torch.inference_mode():
# #             out = self.qg_model.generate(**inputs, max_length=64)
            
# #         return self.qg_tokenizer.decode(out[0], skip_special_tokens=True)

# #     def _validate_question_answer(self, question, original_answer, context):
# #         inputs = self.qa_tokenizer(
# #             question, 
# #             context, 
# #             return_tensors="pt", 
# #             truncation=True, 
# #             max_length=512
# #         ).to(self.device)

# #         with torch.inference_mode():
# #             outputs = self.qa_model(**inputs)
        
# #         start_idx = torch.argmax(outputs.start_logits)
# #         end_idx = torch.argmax(outputs.end_logits)
        
# #         if start_idx > end_idx:
# #             return False

# #         pred_tokens = inputs.input_ids[0][start_idx : end_idx + 1]
# #         predicted_answer = self.qa_tokenizer.decode(pred_tokens, skip_special_tokens=True)

# #         # Use util.cos_sim for efficiency
# #         embeddings = self.filter_model.encode([original_answer, predicted_answer], convert_to_tensor=True, show_progress_bar=False)
# #         similarity = util.cos_sim(embeddings[0], embeddings[1]).item()

# #         return similarity > 0.7

# #     def _generate_distractor_list(self, answer, question, context):
# #         if not self.dg_model: return []
        
# #         # 1. SMART TOKEN BANNING
# #         answer_tokens = self.dg_tokenizer.encode(answer, add_special_tokens=False)
# #         banned_ids = set(answer_tokens)
        
# #         for token in answer_tokens:
# #             decoded = self.dg_tokenizer.decode([token])
# #             spaced_token = self.dg_tokenizer.encode(" " + decoded, add_special_tokens=False)
# #             if spaced_token:
# #                 banned_ids.update(spaced_token)
        
# #         final_banned_ids = [tid for tid in banned_ids if tid > 100]

# #         # 2. INPUT PREP (MPS SAFE)
# #         input_text = f"generate distractor: {question} answer: {answer} context: {context}"
# #         inputs = self.dg_tokenizer(
# #             input_text, 
# #             return_tensors="pt", 
# #             max_length=512, 
# #             truncation=True
# #         ).to(self.device)

# #         # 3. GENERATION
# #         # We keep num_return_sequences=15, but run in inference_mode + FP16 + Vectorized Logits
# #         with torch.inference_mode():
# #             outputs = self.dg_model.generate(
# #                 **inputs,
# #                 max_new_tokens=64,
# #                 do_sample=True,         
# #                 temperature=0.9,
# #                 top_p=0.95,
# #                 num_return_sequences=15, # Kept as requested
# #                 repetition_penalty=2.5,
# #                 logits_processor=LogitsProcessorList([
# #                     VectorizedDistractorProcessor(final_banned_ids, self.device)
# #                 ]),
# #                 early_stopping=True
# #             )

# #         # 4. DECODE
# #         candidates = []
# #         seen_norm = set()
# #         seen_norm.add(self._normalize_text(answer))

# #         for output in outputs:
# #             raw = self.dg_tokenizer.decode(output, skip_special_tokens=True).strip()
# #             norm = self._normalize_text(raw)

# #             if len(raw) < 2: continue
# #             if norm in seen_norm: continue
# #             if any(norm in s for s in seen_norm): continue

# #             candidates.append(raw)
# #             seen_norm.add(norm)

# #         return self._filter_distractors(answer, candidates)[:3]

# #     def _filter_distractors(self, answer, candidates):
# #         if not candidates: return []
# #         approved = []

# #         # Batch encoding (Much faster on GPU)
# #         all_texts = [answer] + candidates
# #         all_embs = self.filter_model.encode(all_texts, convert_to_tensor=True, show_progress_bar=False)
        
# #         ans_emb = all_embs[0]
# #         cand_embs = all_embs[1:]
        
# #         scores = util.cos_sim(ans_emb, cand_embs)[0]

# #         a_words = set(self._normalize_text(answer).split())

# #         for i, dist in enumerate(candidates):
# #             score = scores[i].item()
# #             d_words = set(self._normalize_text(dist).split())
# #             overlap = len(a_words.intersection(d_words)) / len(a_words) if a_words else 0

# #             # Filter out if too semantically similar (synonym) or too much word overlap
# #             if score < 0.85 and overlap < 0.60:
# #                 approved.append(dist)

# #         return approved

# #     # --- 5. MAIN PIPELINE EXECUTION ---

# #     async def generate_questions(self, text: str, count: int, difficulty: str) -> List[GeneratedQuestion]:
# #         domain = self._detect_domain(text)
# #         print(f"\n🧠 Domain Detected: {domain}")
        
# #         clean = self._clean_text(text, domain)
# #         doc = self.nlp(clean)

# #         print("⛏️ Extracting...")
        
# #         raw = self._get_candidates(doc, domain)
# #         all_valid = self._rank_candidates(raw, doc)
        
# #         best_cands = [c for c in all_valid if c['score'] > 0.1]
        
# #         if len(best_cands) < count:
# #             print(f"⚠️ Strict filter found only {len(best_cands)} candidates. Relaxing threshold to 0.04...")
# #             best_cands = [c for c in all_valid if c['score'] > 0.04]
        
# #         if len(best_cands) < count:
# #              print(f"⚠️ Still low. Taking top {count} candidates regardless of score.")
# #              best_cands = all_valid[:count]

# #         print(f"✅ Processing {len(best_cands)} candidates...")

# #         final_questions = []

# #         # We cannot fully batch this loop easily because Distractor generation depends on the *specific* question generated.
# #         # But the internal model calls are now FP16 optimized.
# #         for c in best_cands:
# #             if len(final_questions) >= count:
# #                 break
                
# #             try:
# #                 sent = doc.char_span(c['start'], c['end']).sent.text
# #                 question_text = self._generate_question_text(c['answer'], sent)
                
# #                 # --- VALIDATION STEP ---
# #                 is_valid = self._validate_question_answer(question_text, c['answer'], sent)
# #                 if not is_valid:
# #                     print(f"🗑️ Discarding bad question: {question_text}")
# #                     continue
# #                 # -----------------------

# #                 if not self.dg_model:
# #                     print("⚠️ DG Model not loaded. Skipping.")
# #                     continue
                    
# #                 distractors = self._generate_distractor_list(c['answer'], question_text, sent)

# #                 if len(distractors) == 0: continue
# #                 if len(distractors) == 2: distractors.append("None of these")
# #                 if len(distractors) < 2 and "None of these" not in distractors: continue

# #                 answer_objs = [AnswerOption(answer=c['answer'], correct=True)]
                
# #                 if distractors:
# #                     # Optimized Similarity Calculation
# #                     all_options = [c['answer']] + distractors
# #                     embeddings = self.filter_model.encode(all_options, convert_to_tensor=True, show_progress_bar=False)
# #                     ans_emb = embeddings[0]
# #                     dist_embs = embeddings[1:]
                    
# #                     sim_scores = util.cos_sim(ans_emb, dist_embs)[0].tolist()

# #                     for i, dist in enumerate(distractors):
# #                          answer_objs.append(AnswerOption(
# #                              answer=dist, 
# #                              correct=False, 
# #                              similarity=round(sim_scores[i], 2)
# #                          ))

# #                 final_questions.append(GeneratedQuestion(
# #                     question=question_text,
# #                     answers=answer_objs
# #                 ))
                
# #             except Exception as e:
# #                 print(f"Skipping candidate due to error: {e}")
# #                 continue
        
# #         print(f"✅ Generated {len(final_questions)} questions.")
# #         return final_questions

# # generator_service = QuestionGeneratorService()

# import re
# import os
# import torch
# import spacy
# import pytextrank
# from typing import List
# from sentence_transformers import CrossEncoder, SentenceTransformer, util
# from transformers import (
#     T5Tokenizer, 
#     T5ForConditionalGeneration, 
#     AutoTokenizer, 
#     AutoModelForSeq2SeqLM,
#     AutoModelForQuestionAnswering,  
#     LogitsProcessor, 
#     LogitsProcessorList
# )
# from app.schemas.request import GeneratedQuestion, AnswerOption

# # --- 0. ROBUST CUSTOM PROCESSOR (Safe for Mac/MPS) ---
# class DistractorConstraintProcessor(LogitsProcessor):
#     def __init__(self, answer_ids: List[int]):
#         self.answer_ids = answer_ids

#     def __call__(self, input_ids, scores):
#         # Stable loop that handles empty lists without crashing
#         if not self.answer_ids:
#             return scores
            
#         for word_id in self.answer_ids:
#             scores[:, word_id] = -float("inf")
#         return scores

# class QuestionGeneratorService:
#     def __init__(self):
#         print("⏳ Loading AI Models... (Optimized for Mac/MPS)")

#         # 1. Device & Precision Selection
#         if torch.backends.mps.is_available():
#             self.device = "mps"
#             self.dtype = torch.float16 
#             print("🍎 Apple Silicon GPU Detected (MPS) - Using FP16 Mode")
#         elif torch.cuda.is_available():
#             self.device = "cuda"
#             self.dtype = torch.float16
#             print("🟢 NVIDIA GPU Detected (CUDA) - Using FP16 Mode")
#         else:
#             self.device = "cpu"
#             self.dtype = torch.float32
#             print("⚠️ No GPU detected. Running on CPU.")

#         # A. Extraction Models
#         try:
#             self.nlp = spacy.load("en_core_web_sm", disable=['lemmatizer']) 
#         except OSError:
#             from spacy.cli import download
#             download("en_core_web_sm")
#             self.nlp = spacy.load("en_core_web_sm", disable=['lemmatizer'])
        
#         self.nlp.add_pipe("textrank")
#         self.validator_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device=self.device)

#         # B. Question Generation Model
#         qg_model_name = "valhalla/t5-base-qg-hl"
#         self.qg_tokenizer = AutoTokenizer.from_pretrained(qg_model_name)
        
#         self.qg_model = AutoModelForSeq2SeqLM.from_pretrained(
#             qg_model_name, 
#             torch_dtype=self.dtype
#         ).to(self.device)

#         # C. Filter Model
#         self.filter_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
#         # Note: Keeping SentenceTransformer in float32 to prevent potential MPS casting errors

#         # D. Consistency Validator Model (QA)
#         qa_model_name = "deepset/roberta-base-squad2"
#         self.qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
#         self.qa_model = AutoModelForQuestionAnswering.from_pretrained(
#             qa_model_name
#         ).to(self.device)

#         # E. Distractor Generation Model
#         dg_path = os.path.join(os.getcwd(), "models", "distractor_model")
        
#         self.dg_model = None
#         self.dg_tokenizer = None

#         if os.path.exists(dg_path):
#             try:
#                 self.dg_tokenizer = T5Tokenizer.from_pretrained(dg_path)
#                 self.dg_model = T5ForConditionalGeneration.from_pretrained(
#                     dg_path, 
#                     use_safetensors=True,
#                     torch_dtype=self.dtype
#                 ).to(self.device)
#                 print("✅ Custom Distractor Model Loaded (FP16 Mode)!")
#             except Exception as e:
#                 print(f"⚠️ Failed to load Custom DG Model: {e}")
#         else:
#             print(f"⚠️ Warning: Custom model not found at {dg_path}. Distractors will be skipped.")

#         print(f"✅ All Systems Ready on {self.device}.")

#     # --- 2. CLEANING & NORMALIZATION ---
#     def _normalize_text(self, text):
#         text = re.sub(r'\s?[\(\[]\d+[\)\]]', '', text)
#         text = text.strip(" .,;:-")
#         return " ".join(text.lower().split())

#     def _detect_domain(self, text):
#         citations = len(re.findall(r'\(\w+ et al., \d{4}\)', text)) + \
#                     len(re.findall(r'\[\d+\]', text))
#         if citations > 1: return "SCIENCE"
#         if len(re.findall(r'^\d+\.\s+[A-Z]', text, re.MULTILINE)) > 2: return "INSTRUCTIONAL"
#         if len(re.findall(r'^[A-Z][a-z]+:', text, re.MULTILINE)) > 2: return "DIALOGUE"
#         return "STORY"

#     def _clean_text(self, text, domain):
#         if domain == "SCIENCE":
#             text = re.sub(r'\[[\d,\s]+\]', '', text)
#             text = re.sub(r'\([A-Za-z\s]+,?\s?\d{4}\)', '', text)
#             text = re.sub(r'\bet al\.?', '', text)
#         return re.sub(r'\s+', ' ', text).strip()

#     # --- 3. EXTRACTION ---
#     def _get_candidates(self, doc, domain):
#         candidates = []
#         seen = set()
#         ignore_verbs = {"report", "suggest", "find", "demonstrate"} if domain == "SCIENCE" else set()

#         spans = list(doc.noun_chunks)
#         processed_indices = set()

#         for i in range(len(spans) - 1):
#             if i in processed_indices: continue
#             chunk = spans[i]
#             next_chunk = spans[i+1]
#             gap_tokens = doc[chunk.end : next_chunk.start]
            
#             if len(gap_tokens) == 1 and gap_tokens[0].text.lower() == "of":
#                 merged_span = doc[chunk.start : next_chunk.end]
#                 clean = merged_span.text.strip()
#                 candidates.append({"answer": clean, "start": merged_span.start_char, "end": merged_span.end_char})
#                 seen.add(clean)
#                 processed_indices.add(i); processed_indices.add(i+1)

#         for i, chunk in enumerate(doc.noun_chunks):
#             if i in processed_indices: continue
#             clean = chunk.text.strip()
#             if len(clean) < 3 or chunk.root.pos_ == "PRON": continue
#             if clean.lower() in ["i", "he", "she", "it", "they", "we", "you"]: continue
            
#             is_substring = any(clean in existing['answer'] for existing in candidates)
#             if clean not in seen and not is_substring:
#                 candidates.append({"answer": clean, "start": chunk.start_char, "end": chunk.end_char})
#                 seen.add(clean)

#         for ent in doc.ents:
#             if ent.label_ == "PERSON" and domain == "SCIENCE":
#                 if ent.root.head.lemma_ in ignore_verbs: continue
#             if domain == "INSTRUCTIONAL" and ent.label_ == "CARDINAL": continue

#             if ent.text not in seen:
#                 is_substring = any(ent.text in existing['answer'] for existing in candidates)
#                 if not is_substring:
#                     candidates.append({"answer": ent.text, "start": ent.start_char, "end": ent.end_char})
#                     seen.add(ent.text)

#         return candidates
        
#     def _rank_candidates(self, candidates, doc):
#         if not candidates: return []
#         pairs = [[doc.char_span(c['start'], c['end']).sent.text, c['answer']] for c in candidates]
        
#         scores = self.validator_model.predict(pairs)
#         for i, c in enumerate(candidates): c['score'] = float(scores[i])

#         sorted_cands = sorted(candidates, key=lambda x: x['score'], reverse=True)
#         final, roots = [], set()
#         for c in sorted_cands:
#             root = c['answer'].lower().split()[-1]
#             if root not in roots:
#                 final.append(c)
#                 roots.add(root)
#         return final

#     # --- 4. GENERATION ---
#     def _generate_question_text(self, answer, context):
#         hl_context = context.replace(answer, f"<hl> {answer} <hl>")
#         inputs = self.qg_tokenizer(f"generate question: {hl_context}", return_tensors="pt", max_length=512, truncation=True).to(self.device)
        
#         with torch.inference_mode():
#             out = self.qg_model.generate(**inputs, max_length=64)
            
#         return self.qg_tokenizer.decode(out[0], skip_special_tokens=True)

#     def _generate_distractor_list(self, answer, question, context):
#         if not self.dg_model: return []
        
#         # Smart Token Banning
#         answer_tokens = self.dg_tokenizer.encode(answer, add_special_tokens=False)
#         banned_ids = set(answer_tokens)
#         for token in answer_tokens:
#             decoded = self.dg_tokenizer.decode([token])
#             spaced_token = self.dg_tokenizer.encode(" " + decoded, add_special_tokens=False)
#             if spaced_token:
#                 banned_ids.update(spaced_token)
        
#         final_banned_ids = [tid for tid in banned_ids if tid > 100]

#         input_text = f"generate distractor: {question} answer: {answer} context: {context}"
#         inputs = self.dg_tokenizer(
#             input_text, 
#             return_tensors="pt", 
#             max_length=512, 
#             truncation=True
#         ).to(self.device)

#         with torch.inference_mode():
#             outputs = self.dg_model.generate(
#                 **inputs,
#                 max_new_tokens=64,
#                 do_sample=True,         
#                 temperature=0.9,
#                 top_p=0.95,
#                 num_return_sequences=15, 
#                 repetition_penalty=2.5,
#                 logits_processor=LogitsProcessorList([
#                     DistractorConstraintProcessor(final_banned_ids)
#                 ]),
#                 early_stopping=True
#             )

#         candidates = []
#         seen_norm = set()
#         seen_norm.add(self._normalize_text(answer))

#         for output in outputs:
#             raw = self.dg_tokenizer.decode(output, skip_special_tokens=True).strip()
#             norm = self._normalize_text(raw)
#             if len(raw) < 2: continue
#             if norm in seen_norm: continue
#             if any(norm in s for s in seen_norm): continue
#             candidates.append(raw)
#             seen_norm.add(norm)

#         return self._filter_distractors(answer, candidates)[:3]

#     def _filter_distractors(self, answer, candidates):
#         if not candidates: return []
#         approved = []

#         all_texts = [answer] + candidates
#         all_embs = self.filter_model.encode(all_texts, convert_to_tensor=True, show_progress_bar=False)
        
#         ans_emb = all_embs[0]
#         cand_embs = all_embs[1:]
        
#         scores = util.cos_sim(ans_emb, cand_embs)[0]
#         a_words = set(self._normalize_text(answer).split())

#         for i, dist in enumerate(candidates):
#             score = scores[i].item()
#             d_words = set(self._normalize_text(dist).split())
#             overlap = len(a_words.intersection(d_words)) / len(a_words) if a_words else 0

#             if score < 0.85 and overlap < 0.60:
#                 approved.append(dist)

#         return approved

#     # --- 5. EXECUTION ---
#     async def generate_questions(self, text: str, count: int, difficulty: str) -> List[GeneratedQuestion]:
#         domain = self._detect_domain(text)
#         print(f"\n🧠 Domain Detected: {domain}")
        
#         clean = self._clean_text(text, domain)
#         doc = self.nlp(clean)

#         print("⛏️ Extracting...")
#         raw = self._get_candidates(doc, domain)
#         all_valid = self._rank_candidates(raw, doc)
        
#         best_cands = [c for c in all_valid if c['score'] > 0.1]
#         if len(best_cands) < count: best_cands = [c for c in all_valid if c['score'] > 0.04]
#         if len(best_cands) < count: best_cands = all_valid[:count]

#         print(f"✅ Processing {len(best_cands)} candidates...")
#         final_questions = []

#         for c in best_cands:
#             if len(final_questions) >= count: break
                
#             try:
#                 sent = doc.char_span(c['start'], c['end']).sent.text
#                 question_text = self._generate_question_text(c['answer'], sent)
                
#                 # --- REMOVED VALIDATION LOGIC ---
#                 # We no longer run _validate_question_answer or skip if it returns False.
#                 # Every generated question is accepted.
                
#                 if self.dg_model:
#                     distractors = self._generate_distractor_list(c['answer'], question_text, sent)
                    
#                     # --- REMOVED DISTRACTOR COUNT SKIPPING ---
#                     # We no longer check if len(distractors) == 0 etc.
#                     # We accept whatever distractors are generated.
                    
#                     if len(distractors) == 2: 
#                         distractors.append("None of these")
#                 else:
#                     distractors = []

#                 answer_objs = [AnswerOption(answer=c['answer'], correct=True)]
                
#                 if distractors:
#                     all_options = [c['answer']] + distractors
#                     embeddings = self.filter_model.encode(all_options, convert_to_tensor=True, show_progress_bar=False)
#                     sim_scores = util.cos_sim(embeddings[0], embeddings[1:])[0].tolist()

#                     for i, dist in enumerate(distractors):
#                          answer_objs.append(AnswerOption(
#                              answer=dist, 
#                              correct=False, 
#                              similarity=round(sim_scores[i], 2)
#                          ))

#                 final_questions.append(GeneratedQuestion(
#                     question=question_text,
#                     answers=answer_objs
#                 ))
                
#             except Exception as e:
#                 print(f"Skipping candidate due to error: {e}")
#                 continue
        
#         print(f"✅ Generated {len(final_questions)} questions.")
#         return final_questions

# generator_service = QuestionGeneratorService()



import httpx
import logging
import os
from typing import List
from app.schemas.request import GeneratedQuestion, AnswerOption

logger = logging.getLogger(__name__)

class QuestionGeneratorService:
    def __init__(self):
        # --- DYNAMIC CONFIGURATION ---
        # It's best to keep the URL here, but you can also use an Env Var
        self.kaggle_url = "https://julianne-unvoluminous-nonreliably.ngrok-free.dev/generate"
        
        # Folder names must match exactly what is in /kaggle/input/mcqgen/mcq_bundle/DistractorModels
        self.valid_kaggle_models = [
            't5-base-dgrace', 
            't5-small-dgrace-sciq', 
            't5-base-dgrace-sciq', 
            't5-small-dgrace', 
            't5-base-sciq', 
            't5-small-sciq'
        ]
        
        # Map simple frontend values to the full model folder names
        self.legacy_map = {
            "v1": "t5-base-dgrace",
            "v2": "t5-small-dgrace",
            "v3": "t5-base-sciq",
            "v4": "t5-small-sciq",
            "Medium": "t5-base-dgrace", # Handles if frontend sends difficulty as version
            "Small": "t5-small-dgrace"
        }
        print(f"🚀 Relay Service Active: Targeting {self.kaggle_url}")

    async def generate_questions(self, text: str, count: int, version: str) -> List[GeneratedQuestion]:
        # 1. ROBUST MODEL ROUTING
        version_clean = str(version).strip()
        
        if version_clean in self.valid_kaggle_models:
            kaggle_version = version_clean
        elif version_clean in self.legacy_map:
            kaggle_version = self.legacy_map[version_clean]
        else:
            logger.warning(f"⚠️ Unrecognized model version: '{version_clean}'. Searching for partial match...")
            # Partial match (e.g., 'sciq' matches 't5-base-sciq')
            match = next((m for m in self.valid_kaggle_models if version_clean.lower() in m.lower()), None)
            if match:
                kaggle_version = match
            else:
                kaggle_version = "t5-base-dgrace" # Default Safety
                logger.error(f"🛑 Emergency fallback used: {kaggle_version}")

        # 2. DATA PREPARATION
        payload = {
            "text": text,
            "count": int(count),
            "version": kaggle_version
        }

        # 3. KAGGLE REMOTE CALL
        try:
            # Increased timeout to 300s because QG + Round-Trip Validation takes time
            async with httpx.AsyncClient(timeout=300.0) as client:
                logger.info(f"📡 RELAYING -> Kaggle | Mode: {kaggle_version} | Count: {count}")
                
                response = await client.post(self.kaggle_url, json=payload)
                
                if response.status_code != 200:
                    error_detail = response.json().get('detail', 'Worker Error')
                    raise Exception(f"Kaggle Worker Error: {error_detail}")
                
                data = response.json()
                questions_data = data.get("questions", [])

                # 4. MAP KAGGLE JSON TO PYDANTIC SCHEMAS
                final_questions = []
                for item in questions_data:
                    # The correct answer is always first in our list
                    answer_objs = [
                        AnswerOption(
                            answer=item["answer"], 
                            correct=True, 
                            similarity=1.0
                        )
                    ]
                    
                    # Add Distractors (Generated using our 0.05 - 0.88 similarity logic)
                    for dist in item.get("distractors", []):
                        answer_objs.append(
                            AnswerOption(
                                answer=dist, 
                                correct=False, 
                                similarity=0.0 # Default if Kaggle doesn't return per-distractor score
                            )
                        )
                    
                    final_questions.append(
                        GeneratedQuestion(
                            question=item["question"],
                            answers=answer_objs
                        )
                    )

                logger.info(f"✅ Successfully received {len(final_questions)} questions from Kaggle.")
                return final_questions

        except httpx.ConnectError:
            logger.error("❌ Could not connect to Kaggle. Is Ngrok running?")
            raise Exception("AI Worker is offline. Please check the Kaggle notebook.")
        except Exception as e:
            logger.error(f"❌ Relay Exception: {str(e)}")
            raise e

generator_service = QuestionGeneratorService()