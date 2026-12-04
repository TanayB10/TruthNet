from flask import Flask, request, jsonify, render_template_string
import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import xgboost as xgb
from transformers import AutoTokenizer, AutoModel
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote

app = Flask(__name__)

# ==========================================================================
# PASTE YOUR ImprovedHybridFactChecker CLASS DEFINITION HERE
# Copy the ENTIRE class from your notebook
# ==========================================================================
class BertLSTMWithSubjectAdv(nn.Module):
    def __init__(self, bert, num_subjects, subject_emb_dim=32,
                 hidden_size=128, lstm_layers=1, dropout=0.3):
        super(BertLSTMWithSubjectAdv, self).__init__()
        self.bert = bert
        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True
        )
        self.subject_embedding = nn.Embedding(num_subjects, subject_emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2 + subject_emb_dim, 2)

    def forward(self, input_ids, attention_mask, subject, embeddings=None):
        if embeddings is not None:
            # Handle pre-computed embeddings properly
            seq_length = embeddings.size(1)
            device = embeddings.device
        
            # Create position and token type embeddings
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device).unsqueeze(0).expand(embeddings.size(0), seq_length)
            token_type_ids = torch.zeros((embeddings.size(0), seq_length), dtype=torch.long, device=device)
        
            position_embeddings = self.bert.embeddings.position_embeddings(position_ids)
            token_type_embeddings = self.bert.embeddings.token_type_embeddings(token_type_ids)
        
            # Complete embeddings
            full_embeddings = embeddings + position_embeddings + token_type_embeddings
            full_embeddings = self.bert.embeddings.LayerNorm(full_embeddings)
            full_embeddings = self.bert.embeddings.dropout(full_embeddings)
        
            # FIX: Convert attention mask to float for consistency
            attention_mask_float = attention_mask.float()
        
            # Forward through BERT encoder
            encoder_outputs = self.bert.encoder(
                full_embeddings,
                attention_mask=attention_mask_float
            )
            last_hidden = encoder_outputs.last_hidden_state
        else:
            # Standard forward pass
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = outputs.last_hidden_state
        
        lstm_out, _ = self.lstm(last_hidden)
        pooled = lstm_out[:, -1, :]

        subj_emb = self.subject_embedding(subject)
        combined = torch.cat((pooled, subj_emb), dim=1)

        out = self.dropout(combined)
        out = self.fc(out)
        return out


    def get_embeddings(self, input_ids):
        """Get BERT embeddings for adversarial example generation"""
        embeddings = self.bert.embeddings(input_ids)
        return embeddings

class LLMEarlyScreener:
    """
    LLM-style early screening component that matches your existing pipeline structure
    Uses pattern-based analysis for fake news detection with early exit capability
    """
    
    def __init__(self, device='cuda'):
        self.device = device
        self.name = "LLM_Early_Screener"
    
    def evaluate(self, article, subject="News"):
        """
        Evaluate article for fake news patterns - matches your existing result format
        Returns dict compatible with your test_articles_on_model structure
        """
        try:
            # Preprocess text (matching your approach)
            processed_text = article.strip()
            
            # Detect fake news patterns
            fake_indicators = self._detect_fake_patterns(processed_text)
            
            # Calculate final scores
            fake_prob = fake_indicators['fake_score']
            real_prob = 1.0 - fake_prob
            
            # Determine confidence and label
            if fake_prob > 0.85:  # High confidence fake
                predicted_label = "Fake"
                confidence = fake_prob
                flagged = True
            elif fake_prob < 0.15:  # High confidence real
                predicted_label = "Real"  
                confidence = real_prob
                flagged = False
            else:  # Uncertain - let other components decide
                predicted_label = "Uncertain"
                confidence = max(fake_prob, real_prob)
                flagged = False
            
            return {
                'predicted': predicted_label,
                'confidence': confidence,
                'fake_probability': fake_prob,
                'real_probability': real_prob,
                'flagged': flagged,
                'reasoning': fake_indicators['reasons'],
                'stage': 'LLM_Screening'
            }
            
        except Exception as e:
            return {
                'predicted': 'Uncertain',
                'confidence': 0.5,
                'fake_probability': 0.5,
                'real_probability': 0.5,
                'flagged': False,
                'reasoning': [f'processing_error: {str(e)}'],
                'stage': 'LLM_Error'
            }
    
    def _detect_fake_patterns(self, article):
        """Advanced pattern detection for fake news indicators"""
        article_upper = article.upper()
        fake_score = 0.0
        reasons = []
        
        # Pattern 1: Excessive formatting (caps, exclamation marks)
        caps_ratio = sum(1 for c in article if c.isupper()) / len(article) if article else 0
        exclamation_count = article.count('!')
        
        if caps_ratio > 0.20:
            fake_score += 0.35
            reasons.append(f"excessive_caps_{caps_ratio:.2f}")
        
        if exclamation_count > 8:
            fake_score += 0.30
            reasons.append(f"excessive_exclamations_{exclamation_count}")
        
        # Pattern 2: Clickbait/sensational keywords
        sensational_keywords = [
            'BREAKING NEWS!!!', 'SCIENTISTS HATE HIM', 'DOCTORS DON\'T WANT YOU TO KNOW',
            'SHOCKING REVELATION', 'EXCLUSIVE LEAK', 'GOVERNMENT COVER-UP',
            'WAKE UP SHEEPLE', 'BIG PHARMA', 'SHARE BEFORE THEY DELETE',
            'MIRACLE CURE', 'ONE WEIRD TRICK', 'CLICK HERE BEFORE',
            'THE TRUTH THEY DON\'T WANT', 'BANNED BY THE GOVERNMENT'
        ]
        
        sensational_matches = sum(1 for keyword in sensational_keywords if keyword in article_upper)
        if sensational_matches > 0:
            fake_score += min(sensational_matches * 0.25, 0.60)
            reasons.append(f"sensational_keywords_{sensational_matches}")
        
        # Pattern 3: Conspiracy/supernatural content
        conspiracy_patterns = [
            'MIND CONTROL', 'TELEPATHIC POWERS', 'TIME MACHINE', 'ALIEN',
            'GOVERNMENT CONSPIRACY', 'SECRET TECHNOLOGY', 'DIMENSIONAL',
            'INVISIBLE', 'SUPERNATURAL', 'HIDDEN BY SCIENTISTS'
        ]
        
        conspiracy_matches = sum(1 for pattern in conspiracy_patterns if pattern in article_upper)
        if conspiracy_matches > 0:
            fake_score += min(conspiracy_matches * 0.30, 0.70)
            reasons.append(f"conspiracy_content_{conspiracy_matches}")
        
        # Pattern 4: Urgent action appeals
        urgency_patterns = [
            'SHARE NOW', 'SHARE BEFORE', 'DELETE THIS BEFORE', 'CLICK HERE BEFORE',
            'HURRY', 'URGENT', 'EMERGENCY', 'WARNING', 'ALERT'
        ]
        
        urgency_matches = sum(1 for pattern in urgency_patterns if pattern in article_upper)
        if urgency_matches > 2:
            fake_score += 0.20
            reasons.append(f"urgency_appeals_{urgency_matches}")
        
        # Pattern 5: Professional journalism indicators (negative score)
        professional_indicators = [
            '(Reuters)', '(AP)', '(CNN)', '(BBC)', 'according to officials',
            'researchers said', 'study shows', 'data indicates', 'experts believe',
            'officials confirmed', 'analysis shows'
        ]
        
        professional_matches = sum(1 for indicator in professional_indicators 
                                 if indicator.lower() in article.lower())
        if professional_matches > 0:
            fake_score -= min(professional_matches * 0.20, 0.50)
            reasons.append(f"professional_journalism_{professional_matches}")
        
        # Pattern 6: Proper news structure
        if article.startswith(('WASHINGTON', 'LONDON', 'TOKYO', 'BERLIN', 'PARIS', 'NEW YORK')):
            fake_score -= 0.25
            reasons.append("proper_dateline")
        
        # Ensure score is between 0 and 1
        fake_score = max(0.0, min(1.0, fake_score))
        
        return {
            'fake_score': fake_score,
            'reasons': reasons
        }


# Enhanced test function with LLM early screening integration
def test_articles_with_llm_screening(model, tokenizer, subject_encoder, articles, expected_labels, 
                                   subjects=None, device='cuda', llm_screener=None):
    """
    Enhanced version of your test_articles_on_model with LLM early screening
    Maintains the exact same structure and output format as your original function
    """
    
    if llm_screener is None:
        llm_screener = LLMEarlyScreener(device=device)
    
    model.eval()
    results = []
    default_subject = "News"
    
    print(f"🚀 Testing {len(articles)} articles with LLM Early Screening...")
    print("=" * 60)
    
    # Statistics tracking
    llm_early_exits = 0
    full_pipeline_runs = 0
    
    for i, (article, expected_label) in enumerate(zip(articles, expected_labels)):
        if i % 20 == 0:
            print(f"Progress: {i+1}/{len(articles)} articles processed...")
        
        # Handle subject (matching your logic)
        if subjects and i < len(subjects):
            subject = subjects[i]
        else:
            subject = default_subject
        
        # Stage 1: LLM Early Screening
        llm_result = llm_screener.evaluate(article, subject)
        
        # Early exit decision (high confidence fake detection)
        if llm_result['flagged'] and llm_result['confidence'] > 0.85:
            # Use LLM result directly
            predicted_label = llm_result['predicted']
            confidence = llm_result['confidence']
            fake_prob = llm_result['fake_probability']
            real_prob = llm_result['real_probability']
            stage_completed = 'LLM_Early_Exit'
            llm_early_exits += 1
            
        else:
            # Continue with your existing BERT+LSTM pipeline
            full_pipeline_runs += 1
            
            # Your original processing logic (unchanged)
            try:
                processed_text = article.strip()  # Simplified since ps might not be available
            except:
                processed_text = article.strip()
            
            # Encode subject (your original logic)
            try:
                subject_encoded = subject_encoder.transform([subject])[0]
            except:
                subject_encoded = 0
            
            # Tokenize (your original logic)
            inputs = tokenizer(
                [processed_text],
                padding='max_length',
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            
            # Move to device and get prediction (your original logic)
            input_ids = inputs['input_ids'].to(device)
            attention_mask = inputs['attention_mask'].to(device)
            subject_tensor = torch.tensor([subject_encoded], dtype=torch.long).to(device)
            
            # Get model prediction (your original logic)
            with torch.no_grad():
                outputs = model(input_ids, attention_mask, subject_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_class = outputs.argmax(dim=1).item()
                confidence = probabilities.max().item()
                
                predicted_label = "Real" if predicted_class == 1 else "Fake"
                
                probs_numpy = probabilities.cpu().numpy()[0]
                fake_prob = float(probs_numpy[0])
                real_prob = float(probs_numpy[1])
                
                stage_completed = 'Full_Pipeline'
        
        # Determine correctness (your original logic)
        is_correct = predicted_label == expected_label
        
        # Store results in your exact format with additional LLM info
        result = {
            'article_id': i + 1,
            'article_preview': article[:100] + '...' if len(article) > 100 else article,
            'expected': expected_label,
            'predicted': predicted_label,
            'confidence': confidence,
            'fake_probability': fake_prob,
            'real_probability': real_prob,
            'correct': is_correct,
            'subject_used': subject,
            'stage_completed': stage_completed,  # New field
            'llm_reasoning': llm_result.get('reasoning', [])  # New field
        }
        results.append(result)
    
    # Print pipeline statistics
    print(f"\n📊 PIPELINE STATISTICS:")
    print(f"LLM Early Exits: {llm_early_exits}")
    print(f"Full Pipeline Runs: {full_pipeline_runs}")
    print(f"Efficiency Gain: {(llm_early_exits/len(articles)*100):.1f}% early exits")
    
    return results


class ImprovedFactCheckConfig:
    def __init__(self):
        # Expanded trusted sources
        self.trusted_domains = [
            'reuters.com', 'ap.org', 'bbc.com', 'cnn.com', 'theguardian.com',
            'nytimes.com', 'washingtonpost.com', 'npr.org', 'abcnews.go.com',
            'cbsnews.com', 'nbcnews.com', 'usatoday.com', 'wsj.com', 'time.com',
            'bloomberg.com', 'economist.com', 'politico.com', 'axios.com',
            'nasa.gov', 'cdc.gov', 'who.int', 'nature.com', 'science.org',
            'harvard.edu', 'mit.edu', 'stanford.edu', 'nih.gov'
        ]
        
        # Fake news red flags
        self.fake_indicators = [
            'BREAKING NEWS!!!', 'SCIENTISTS HATE', 'DOCTORS DON\'T WANT',
            'GOVERNMENT HIDING', 'BIG PHARMA', 'WAKE UP', 'SHARE BEFORE',
            'CLICK HERE', 'MIRACLE CURE', 'SECRET REVEALED'
        ]
        
        # Impossible claims
        self.impossible_claims = [
            'telepathic', 'teleport', 'time travel', 'anti-gravity',
            'unlimited energy', '100% success', 'cure all diseases',
            'reverse aging', 'read minds', 'predict future'
        ]

class EnhancedContentAnalyzer:
    def __init__(self, config):
        self.config = config
    
    def analyze_content_credibility(self, text):
        """Enhanced content analysis with multiple credibility factors"""
        credibility_score = 0.5  # Start neutral
        
        # Check for fake news indicators
        fake_flags = sum(1 for indicator in self.config.fake_indicators 
                        if indicator.lower() in text.lower())
        
        # Check for impossible claims (weighted higher)
        impossible_flags = sum(2 for claim in self.config.impossible_claims 
                             if claim.lower() in text.lower())
        
        # Professional formatting bonus
        professional_score = 0
        if re.search(r'[A-Z]+ \(Reuters\)|Associated Press|BBC News', text):
            professional_score += 0.2
        if re.search(r'according to|reported|announced|confirmed', text):
            professional_score += 0.1
        
        # Calculate penalties
        fake_penalty = min(0.3, fake_flags * 0.1)
        impossible_penalty = min(0.6, impossible_flags * 0.15)
        
        # Final credibility score
        credibility_score = max(0, credibility_score + professional_score - fake_penalty - impossible_penalty)
        
        return credibility_score, fake_flags, impossible_flags
    
class EnhancedWebVerifier:
    def __init__(self, config):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def search_and_verify(self, query, max_results=15):
        """Enhanced search with better source detection"""
        try:
            clean_query = self.optimize_query(query)
            results = self.search_google_news(clean_query, max_results)
            verified_results = self.analyze_results(results, query)
            return verified_results
        except Exception as e:
            print(f"    ❌ Search error: {e}")
            return []
    
    def optimize_query(self, query):
        """Optimize search query for better results"""
        # Extract key terms and entities
        words = query.split()
        important_words = []
        
        for word in words:
            # Prioritize capitalized words, organizations, technical terms
            if (word[0].isupper() or len(word) > 6 or 
                any(term in word.lower() for term in ['nasa', 'study', 'research', 'university'])):
                important_words.append(word)
        
        return ' '.join(important_words[:5])
    
    def search_google_news(self, query, max_results):
        """Search Google News with improved parsing"""
        try:
            url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
            response = self.session.get(url, timeout=15)
            
            if response.status_code != 200:
                return []
            
            soup = BeautifulSoup(response.content, 'xml')
            items = soup.find_all('item')[:max_results]
            
            results = []
            for item in items:
                try:
                    result = {
                        'title': item.title.text if item.title else '',
                        'description': item.description.text if item.description else '',
                        'link': item.link.text if item.link else '',
                        'source': item.source.text if item.source else ''
                    }
                    if result['title']:
                        results.append(result)
                except:
                    continue
            
            print(f"    📰 Found {len(results)} articles")
            return results
        except Exception as e:
            print(f"    ❌ Search failed: {e}")
            return []
    
    def analyze_results(self, results, original_query):
        """Analyze and score results for trustworthiness"""
        analyzed_results = []
        trusted_count = 0
        
        for result in results:
            is_trusted = self.is_trusted_source(result.get('link', ''), result.get('source', ''))
            if is_trusted:
                trusted_count += 1
            
            relevance = self.calculate_relevance(original_query, 
                                               result.get('title', '') + ' ' + result.get('description', ''))
            
            if relevance > 0.05:  # Minimum relevance threshold
                analyzed_results.append({
                    'title': result['title'],
                    'source': result['source'],
                    'link': result['link'],
                    'is_trusted': is_trusted,
                    'relevance_score': relevance
                })
        
        analyzed_results.sort(key=lambda x: (x['is_trusted'], x['relevance_score']), reverse=True)
        print(f"    ✅ {trusted_count} trusted sources found")
        return analyzed_results
    
    def is_trusted_source(self, url, source_name):
        """Enhanced trusted source detection"""
        url_lower = url.lower()
        source_lower = source_name.lower()
        
        # Direct domain matching
        for domain in self.config.trusted_domains:
            if domain in url_lower:
                return True
        
        # Source name matching
        trusted_names = {
            'reuters': ['reuters'],
            'associated press': ['ap', 'associated press'],
            'bbc': ['bbc'],
            'cnn': ['cnn'],
            'nasa': ['nasa'],
            'nature': ['nature'],
            'science': ['science']
        }
        
        for key, variants in trusted_names.items():
            for variant in variants:
                if variant in source_lower:
                    return True
        
        return False
    
    def calculate_relevance(self, query, content):
        """Enhanced relevance calculation"""
        if not query or not content:
            return 0.0
        
        query_words = set(word.lower() for word in query.split() if len(word) > 2)
        content_words = set(word.lower() for word in content.split() if len(word) > 2)
        
        if not query_words:
            return 0.0
        
        intersection = query_words.intersection(content_words)
        
        # Multiple similarity measures
        jaccard = len(intersection) / len(query_words.union(content_words)) if query_words.union(content_words) else 0
        coverage = len(intersection) / len(query_words)
        
        # Bonus for important matches
        important_bonus = 0
        for word in intersection:
            if word in ['nasa', 'study', 'research', 'university', 'scientists']:
                important_bonus += 0.1
        
        return min(1.0, (jaccard + coverage) / 2 + important_bonus)

class ImprovedHybridFactChecker:
    def __init__(self, ml_model=None, tokenizer=None, subject_encoder=None, device='cuda', xgb_booster=None):
        self.config = ImprovedFactCheckConfig()
        self.content_analyzer = EnhancedContentAnalyzer(self.config)
        self.web_verifier = EnhancedWebVerifier(self.config)
        
        # ML Model components (your trained model)
        self.ml_model = ml_model
        self.tokenizer = tokenizer
        self.subject_encoder = subject_encoder
        self.device = device
        self.xgb_booster = xgb_booster 
    
    def ensemble_predict(self, features):
        """
        Input: feature vector: [ml_real_prob, imposs_score, max_claim_score, content_cred, web_trusted_ratio]
        Output: probability of Fake class (float)
        """
        if self.xgb_booster is None:
            return 0.5

        features_array = np.array(features).reshape(1, -1)
        dtest = xgb.DMatrix(features_array)
        fake_prob = float(self.xgb_booster.predict(dtest)[0])
        return fake_prob
    
    def comprehensive_fact_check(self, article_text, article_title=""):
        print(f"\n🔍 COMPREHENSIVE FACT-CHECK ANALYSIS")
        print("=" * 60)
        
        # 1. ML Model prediction on full article
        ml_result = None
        if self.ml_model and self.tokenizer:
            ml_result = self.get_ml_prediction(article_text)
            print(f"📊 ML Model: {ml_result['predicted_label']} (Confidence: {ml_result['confidence']:.3f})")
        
        # 2. Pattern-based impossibility detection
        impossibility_result = self.detect_impossible_claims(article_text)
        print(f"🚨 Impossibility Check: Score {impossibility_result['impossibility_score']:.3f}")
        if impossibility_result['impossible_patterns']:
            print(f"   Detected: {impossibility_result['impossible_patterns']}")
        
        # 3. High impossibility → immediate Fake
        if impossibility_result['impossibility_score'] > 0.7:
            return {
                'verdict': "LIKELY FAKE",
                'confidence': impossibility_result['impossibility_score'],
                'score': 1.0 - impossibility_result['impossibility_score'],
                'stage': 'High_Impossibility_Fake'
            }
        
        # 4. Extract claims for verification
        claims = self.generate_verification_queries(article_text, article_title)
        print(f"🔍 Extracted {len(claims)} claims for verification")
        
        # 5. Claim-based verification using your trained model
        claim_fake_scores = []
        for i, claim in enumerate(claims):
            score = self.verify_claim_with_model(claim)
            claim_fake_scores.append(score)
            print(f"🤖 Claim {i+1} Fake Score: {score:.3f} for '{claim[:60]}...'")
        
        max_claim_score = max(claim_fake_scores) if claim_fake_scores else 0.0
        
        # 6. High claim fake score → Fake
        if max_claim_score > 0.25:
            print("🚨 High claim fake score detected → Fake")
            return {
                'verdict': "LIKELY FAKE",
                'confidence': max_claim_score,
                'score': 1.0 - max_claim_score,
                'stage': 'ClaimVerifier_Fake'
            }
        
        # 7. Content analysis
        content_credibility, fake_flags, impossible_flags = self.content_analyzer.analyze_content_credibility(article_text)
        print(f"📝 Content Analysis: {content_credibility:.3f} (Fake flags: {fake_flags}, Impossible: {impossible_flags})")
        
        # 8. Content analyzer impossible flags → Fake
        if impossible_flags > 0:
            return {
                'verdict': "LIKELY FAKE",
                'confidence': 0.8,
                'score': 0.2,
                'stage': 'ContentAnalyzer_Impossible'
            }
        
        # 9. Web verification for uncertain cases
        total_trusted = 0
        total_sources = 0
        discrepancy_flags = 0
        if impossibility_result['impossibility_score'] < 0.3 and max_claim_score < 0.4:
            queries = self.generate_verification_queries(article_text, article_title)
            print(f"🔍 Running web verification for {len(queries)} queries")
            
            for i, claim in enumerate(queries):
                try:
                    quoted_results = self.web_verifier.search_and_verify(f'"{claim}"')  # exact phrase search
                    unquoted_results = self.web_verifier.search_and_verify(claim)     # broad search (no quotes)
                    
                    trusted_quoted = sum(1 for r in quoted_results if r['is_trusted'])
                    trusted_unquoted = sum(1 for r in unquoted_results if r['is_trusted'])
                    
                    # Count trusted hits for final scoring
                    total_trusted += trusted_quoted
                    total_sources += len(quoted_results)
                    
                    # Calculate discrepancy: have unquoted hits but zero quoted hits means suspicious
                    if trusted_unquoted > 0 and trusted_quoted == 0:
                        discrepancy_flags += 1
                    
                    print(f"  Query {i+1}: quoted={trusted_quoted}/{len(quoted_results)} trusted, "
                          f"unquoted={trusted_unquoted}/{len(unquoted_results)} trusted")
                except Exception as e:
                    print(f"    ❌ Web verification error: {e}")
        
        # 10. Final verdict calculation using logistic regression ensemble
        final_assessment = self.calculate_final_verdict(
            ml_result, content_credibility, fake_flags, impossible_flags,
            total_trusted, total_sources, impossibility_result, max_claim_score
        )
        
        print(f"\n🎯 FINAL VERDICT: {final_assessment['verdict']}")
        print(f"📊 CONFIDENCE: {final_assessment['confidence_level']}")
        print(f"⭐ SCORE: {final_assessment['final_score']:.3f}/1.0")
        
        return {
            'verdict': final_assessment['verdict'],
            'confidence': final_assessment['confidence_level'],
            'score': final_assessment['final_score'],
            'stage': final_assessment.get('stage', 'Ensemble_Assessment'),
            'claim_scores': claim_fake_scores,
            'impossibility_score': impossibility_result['impossibility_score'],
            'ml_result': ml_result,
            'content_credibility': content_credibility,
            'trusted_sources': total_trusted,
            'total_sources': total_sources
        }
    
    def calculate_final_verdict(self, ml_result, content_credibility, fake_flags, 
                               impossible_flags, trusted_sources, total_sources, 
                               impossibility_result, max_claim_score):
        
        ml_score = ml_result['real_probability'] if ml_result else 0.5
        impossibility_score = impossibility_result['impossibility_score']
        content_score = content_credibility
        claim_score = max_claim_score
        web_ratio = min(1.0, trusted_sources / max(1, total_sources)) if total_sources > 0 else 0.5
        
        features = [ml_score, impossibility_score, claim_score, content_score, web_ratio]
        
        fake_prob = self.ensemble_predict(features)

        # Since 0=Fake, 1=Real, fake_prob represents probability of being Real
        # So we need to invert: if fake_prob > 0.5, it's predicting Real
        if fake_prob < 0.5:  # Low probability = Fake
            verdict = "LIKELY FAKE"
            confidence = 1 - fake_prob
        else:  # High probability = Real
            verdict = "LIKELY REAL"
            confidence = fake_prob
        
        return {
            'final_score': fake_prob,
            'verdict': verdict,
            'confidence_level': confidence,
            'stage': 'XGBoost_Ensemble_Assessment'
        }
    
    def verify_claim_with_model(self, claim):
        """
        Use your trained BERT+LSTM model to verify individual claims
        Returns fake probability (0-1, higher = more likely fake)
        """
        try:
            # Create synthetic context for the claim
            title_input = claim
            text_input = "Claim verification context."
            subject_input = "factCheck"
            
            # Preprocess text if available
            try:
                import preprocess_kgptalkie as ps
                processed_text = ps.remove_special_chars(str(text_input))
            except:
                processed_text = text_input.strip()
            
            # Encode subject
            try:
                subject_encoded = self.subject_encoder.transform([subject_input])[0]
            except:
                subject_encoded = 0  # Default fallback
            
            # Tokenize using your trained tokenizer
            inputs = self.tokenizer(
                [title_input + " " + processed_text],
                padding='max_length',
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            
            # Move to device
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            subject_tensor = torch.tensor([subject_encoded], dtype=torch.long).to(self.device)
            
            # Run through your model
            with torch.no_grad():
                outputs = self.ml_model(input_ids, attention_mask, subject_tensor)
                probabilities = F.softmax(outputs, dim=1)
                fake_probability = float(probabilities.cpu().numpy()[0][0])
            
            return fake_probability
            
        except Exception as e:
            print(f"Claim verification error: {e}")
            return 0.0  # Default to not fake if error
    
    def detect_impossible_claims(self, article_text):
        """
        Enhanced impossibility detection with comprehensive patterns
        """
        text_lower = article_text.lower()
        impossibility_score = 0.0
        impossible_patterns = []
        
        # Comprehensive impossible claim patterns
        impossible_claims = [
            # Biological impossibilities
            (r'humans?.*photosynthesize|photosynthesis.*humans?|absorb.*nutrients.*skin', 0.95, 'human_photosynthesis_impossible'),
            (r'reverse.*diabetes.*\d+.*days|cure.*diabetes.*(coffee|chocolate|cinnamon)', 0.85, 'instant_diabetes_cure_impossible'),
            (r'extend.*lifespan.*\d+.*years|lifespan.*extended.*\d+.*years', 0.80, 'lifespan_extension_exaggerated'),
            (r'eliminate.*need.*sleep|never.*sleep|sleep.*unnecessary', 0.90, 'eliminate_sleep_impossible'),
            (r'regrow.*teeth|regenerate.*teeth|teeth.*regrow', 0.85, 'tooth_regeneration_impossible'),
            (r'breathe.*underwater.*hours|underwater.*breathing.*pill', 0.90, 'underwater_breathing_impossible'),
            (r'walk.*water.*shoes|shoes.*walk.*water', 0.90, 'water_walking_impossible'),
            
            # Medical impossibilities
            (r'prevent.*cancer.*9[0-9].*percent|cure.*all.*cancer', 0.90, 'cancer_cure_impossible'),
            (r'cure.*(all|any).*disease|prevent.*all.*(disease|illness)', 0.90, 'universal_cure_impossible'),
            (r'prevent.*(disease|illness).*9[0-9].*percent', 0.85, 'medical_prevention_exaggerated'),
            (r'music.*prevent.*heart.*disease|classical.*music.*heart.*9[0-9]', 0.80, 'music_medical_prevention_exaggerated'),
            (r'reverse.*aging.*\d+.*years|anti.*aging.*\d+.*years', 0.85, 'reverse_aging_impossible'),
            (r'increase.*iq.*\d+.*points|boost.*intelligence.*\d+', 0.80, 'iq_enhancement_impossible'),
            (r'regenerate.*brain.*cells.*\d+.*days|brain.*cell.*regeneration', 0.85, 'brain_regeneration_exaggerated'),
            
            # Animal communication
            (r'dolphins?.*communicate.*humans|translation.*device.*(dolphins?|marine)', 0.85, 'dolphin_human_communication_impossible'),
            (r'taught.*(dolphins?|animals).*communicate.*humans', 0.85, 'animal_human_communication_impossible'),
            
            # Technology impossibilities
            (r'charge.*emotional.*energy|phones.*charge.*emotions', 0.90, 'emotion_charging_impossible'),
            (r'predict.*future.*\d+.*percent|forecast.*events.*\d+.*accuracy', 0.85, 'future_prediction_impossible'),
            (r'read.*thoughts|thought.*reading|mind.*reading.*device', 0.90, 'mind_reading_impossible'),
            (r'cars.*positive.*thinking|vehicle.*powered.*optimism', 0.95, 'thought_powered_vehicles_impossible'),
            (r'dream.*editing|edit.*dreams.*real.*time', 0.85, 'dream_editing_impossible'),
            
            # Physics impossibilities
            (r'artificial.*gravity.*sound|gravity.*sound.*waves', 0.95, 'sound_gravity_impossible'),
            (r'artificial.*gravity.*electromagnetic|gravity.*electromagnetic.*field', 0.95, 'artificial_gravity_impossible'),
            (r'time.*travel.*backwards|robots.*time.*travel', 0.95, 'time_travel_impossible'),
            (r'teleportation|teleport|transport.*instantly', 0.90, 'teleportation_impossible'),
            (r'moonlight.*electricity|solar.*moonlight.*power|generates.*electricity.*moonlight', 0.90, 'moonlight_power_impossible'),
            
            # Economic impossibilities
            (r'fed.*digital.*currency.*crypto|federal.*reserve.*(crypto|bitcoin)', 0.75, 'fed_crypto_policy_impossible'),
            (r'eliminate.*inflation.*music|printing.*money.*jazz', 0.85, 'music_inflation_impossible'),
            (r'emotional.*currencies|trading.*emotions', 0.85, 'emotion_currency_impossible'),
        ]

        extra_impossible_patterns = [
            (r'electricity.*powered.*by.*human.*brain', 0.8, 'brain_powered_electricity_impossible'),
            (r'political.*decisions.*made.*by.*animals', 0.85, 'animal_politics_impossible'),
            (r'government.*control.*via.*music.*frequencies', 0.75, 'music_control_impossible'),
            (r'economy.*boost.*through.*mass.*laughter', 0.7, 'laughter_economy_impossible'),
        ]

        impossible_claims.extend(extra_impossible_patterns)
        
        # Check patterns
        for pattern, score, reason in impossible_claims:
            if re.search(pattern, text_lower):
                impossibility_score = max(impossibility_score, score)
                impossible_patterns.append(reason)
        
        # Bonus for multiple patterns
        if len(impossible_patterns) > 1:
            impossibility_score = min(1.0, impossibility_score + 0.1)
        
        return {
            'impossibility_score': impossibility_score,
            'impossible_patterns': impossible_patterns,
            'has_impossible_claims': impossibility_score > 0.7
        }
    
    def get_ml_prediction(self, article_text):
        """Get ML model prediction on full article"""
        try:
            # Preprocess text
            try:
                import preprocess_kgptalkie as ps
                processed_text = ps.remove_special_chars(str(article_text))
            except:
                processed_text = article_text.strip()
            
            # Tokenize
            inputs = self.tokenizer([processed_text], padding='max_length', 
                                  truncation=True, max_length=128, return_tensors="pt")
            
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            subject_tensor = torch.tensor([0], dtype=torch.long).to(self.device)
            
            with torch.no_grad():
                outputs = self.ml_model(input_ids, attention_mask, subject_tensor)
                probabilities = F.softmax(outputs, dim=1)
                predicted_class = outputs.argmax(dim=1).item()
                confidence = probabilities.max().item()
            
            return {
                'predicted_class': predicted_class,
                'predicted_label': "Real" if predicted_class == 1 else "Fake",
                'confidence': confidence,
                'fake_probability': float(probabilities.cpu().numpy()[0][0]),
                'real_probability': float(probabilities.cpu().numpy()[0][1])
            }
        except Exception as e:
            print(f"ML prediction error: {e}")
            return None
    
    def generate_verification_queries(self, text, title):
        """Generate verification queries from text"""
        queries = []
        
        if title:
            queries.append(title)
        
        # Extract key sentences with announcements/discoveries
        sentences = re.split(r'[.!?]+', text)
        extended_claims = []
        
        for i, sentence in enumerate(sentences):
            if (len(sentence) > 30 and
                any(word in sentence.lower() for word in ['announced', 'discovered', 'found', 'reported', 'developed', 'proven', 'confirmed'])):
                # Include surrounding sentence if possible for context
                context = ""
                if i > 0:
                    context += sentences[i-1] + " "
                context += sentence
                if i+1 < len(sentences):
                    context += " " + sentences[i+1]
                
                extended_claims.append(context.strip())
                if len(extended_claims) >= 7:
                    break

        # Append extended claims to queries (avoiding duplicates)
        for claim in extended_claims:
            if claim not in queries:
                queries.append(claim)
        
        return queries[:7]
    
    def calculate_final_verdict(self, ml_result, content_credibility, fake_flags, 
                               impossible_flags, trusted_sources, total_sources, 
                               impossibility_result, max_claim_score):
        """Calculate final verdict with all components"""
        
        # Component scores
        ml_score = ml_result['real_probability'] if ml_result else 0.5
        content_score = content_credibility
        impossibility_score = impossibility_result['impossibility_score']
        claim_fake_score = max_claim_score
        
        # Web verification score
        verification_score = min(1.0, trusted_sources / max(1, total_sources)) if total_sources > 0 else 0.5
        
        # Weighted combination (adjusted for claim verification)
        final_score = (
            ml_score * 0.25 +
            content_score * 0.25 +
            (1 - impossibility_score) * 0.2 +
            (1 - claim_fake_score) * 0.2 +
            verification_score * 0.1
        )
        
        # Determine verdict
        if final_score >= 0.75:
            verdict = "LIKELY REAL"
            confidence = "HIGH"
        elif final_score >= 0.6:
            verdict = "POSSIBLY REAL"
            confidence = "MEDIUM-HIGH"
        elif final_score >= 0.4:
            verdict = "UNCERTAIN"
            confidence = "MEDIUM"
        elif final_score >= 0.25:
            verdict = "POSSIBLY FAKE"
            confidence = "MEDIUM-HIGH"
        else:
            verdict = "LIKELY FAKE"
            confidence = "HIGH"
        
        return {
            'final_score': final_score,
            'verdict': verdict,
            'confidence_level': confidence,
            'stage': 'Final_Assessment'
        }


# ==========================================================================
# END OF CLASS DEFINITION
# ==========================================================================

# Load your pipeline

try:
    # Use GPU if available, otherwise CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    pipeline = joblib.load("final_factcheck_pipeline.pkl")
    
    # Move model to GPU
    if hasattr(pipeline, 'ml_model') and hasattr(pipeline.ml_model, 'to'):
        pipeline.ml_model = pipeline.ml_model.to(device)
    
    # Update device in checker
    if hasattr(pipeline, 'device'):
        pipeline.device = device
    
    print("✅ Pipeline loaded successfully on GPU!")
except Exception as e:
    print(f"❌ Error loading pipeline: {e}")
    print("💡 Make sure final_factcheck_pipeline.pkl is in the same folder as app.py")
    pipeline = None



HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>TruthNet - Fake News Detector</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h2 {
            color: #333;
            text-align: center;
        }
        form {
            display: flex;
            flex-direction: column;
        }
        label {
            margin-top: 15px;
            font-weight: bold;
            color: #555;
        }
        input, textarea {
            padding: 10px;
            margin-top: 5px;
            border: 1px solid #ddd;
            border-radius: 4px;
            font-family: Arial, sans-serif;
            font-size: 14px;
        }
        textarea {
            min-height: 150px;
            resize: vertical;
        }
        button {
            margin-top: 15px;
            padding: 12px;
            background-color: #008CBA;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
        }
        button:hover {
            background-color: #007399;
        }
        button:disabled {
            background-color: #ccc;
            cursor: not-allowed;
        }
        .verdict {
            margin-top: 20px;
            padding: 15px;
            border-radius: 4px;
            border-left: 5px solid;
        }
        .verdict.real {
            background-color: #d4edda;
            border-color: #28a745;
            color: #155724;
        }
        .verdict.believable {
            background-color: #fff3cd;
            border-color: #ffc107;
            color: #856404;
        }
        .verdict.obvious {
            background-color: #f8d7da;
            border-color: #f5c6cb;
            color: #721c24;
        }
        .error {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
            color: #721c24;
            padding: 12px;
            border-radius: 4px;
            margin-top: 15px;
        }
        .loading {
            text-align: center;
            color: #008CBA;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <div class="container">
        <h2>🔍 TruthNet </h2>
        <form id="analysisForm">
            <label for="title">Article Title:</label>
            <input type="text" id="title" name="title" placeholder="Enter the news article title" required>
            
            <label for="text">Article Text:</label>
            <textarea id="text" name="text" placeholder="Enter the full news article text" required></textarea>
            
            <button type="submit" id="submitBtn">Analyze Article</button>
        </form>
        
        <div id="resultDiv"></div>
    </div>

    <script>
        document.getElementById('analysisForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const title = document.getElementById('title').value;
            const text = document.getElementById('text').value;
            const resultDiv = document.getElementById('resultDiv');
            const submitBtn = document.getElementById('submitBtn');
            
            // Show loading state
            resultDiv.innerHTML = '<div class="loading">⏳ Analyzing article...</div>';
            submitBtn.disabled = true;
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                    body: `title=${encodeURIComponent(title)}&text=${encodeURIComponent(text)}`
                });
                
                const data = await response.text();
                resultDiv.innerHTML = data;
            } catch (error) {
                resultDiv.innerHTML = `<div class="error">❌ Error: ${error.message}</div>`;
            } finally {
                submitBtn.disabled = false;
            }
        });
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE)

@app.route("/predict", methods=["POST"])
def predict():
    if pipeline is None:
        return '<div class="error">❌ Error: Pipeline not loaded. Check your .pkl file.</div>'
    
    title = request.form.get("title", "").strip()
    text = request.form.get("text", "").strip()
    
    if not title or not text:
        return '<div class="error">❌ Please enter both title and article text.</div>'
    
    try:
        result = pipeline.comprehensive_fact_check(text, title)
        
        verdict = result.get("verdict", "UNKNOWN")
        confidence_level = result.get("confidence", "MEDIUM")  # This returns "HIGH", "MEDIUM", etc.
        confidence_score = result.get("score", 0.5)  # This is the numeric score 0-1
        
        # Determine verdict class
        if "REAL" in verdict.upper():
            verdict_class = "real"
            emoji = "✅"
        elif "BELIEVABLE" in verdict.upper():
            verdict_class = "believable"
            emoji = "⚠️"
        else:
            verdict_class = "obvious"
            emoji = "❌"
        
        # Convert score to percentage
        if isinstance(confidence_score, float) and confidence_score <= 1:
            confidence_pct = confidence_score * 100
        else:
            confidence_pct = float(confidence_score)
        
        html = f"""
        <div class="verdict {verdict_class}">
            <h3>{emoji} Verdict: {verdict}</h3>
            <p><strong>Confidence Level:</strong> {confidence_level}</p>
            <p><strong>Score:</strong> {confidence_pct:.1f}%</p>
            <p><strong>Details:</strong></p>
            <pre style="background-color: rgba(0,0,0,0.05); padding: 10px; border-radius: 4px; overflow-x: auto;">{str(result)}</pre>
        </div>
        """
        return html
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback.print_exc()
        return f'<div class="error">❌ Error during analysis: {error_msg}</div>'


if __name__ == "__main__":
    print("🚀 Starting TruthNet server on http://localhost:5000")
    print("📝 Open your browser and navigate to http://localhost:5000")
    app.run(debug=True, port=5000)
