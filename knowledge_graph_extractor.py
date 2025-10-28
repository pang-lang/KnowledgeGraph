"""
Knowledge Graph Extraction with Personality Trait Modeling

This module provides a comprehensive pipeline for extracting knowledge graphs from text documents,
including entity extraction, relation extraction, personality trait modeling, and visualization.

Pipeline: Text Document -> spaCy NLP (NER + Dependencies) -> Entity Extraction -> 
Relation Extraction -> Personality Trait Extraction -> NetworkX Graph Construction -> 
Visualization (Pyvis/Plotly)
"""

import spacy
import networkx as nx
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set, Any
import re
from collections import defaultdict, Counter
import json
from dataclasses import dataclass
from textblob import TextBlob
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

@dataclass
class Entity:
    """Represents an entity in the knowledge graph"""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0
    personality_traits: Dict[str, float] = None
    
    def __post_init__(self):
        if self.personality_traits is None:
            self.personality_traits = {}

@dataclass
class Relation:
    """Represents a relation between entities"""
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    context: str = ""

class PersonalityExtractor:
    """Extracts personality traits from text using various methods"""
    
    def __init__(self):
        # Big Five personality traits keywords
        self.trait_keywords = {
            'openness': ['creative', 'imaginative', 'curious', 'artistic', 'open-minded', 
                        'innovative', 'original', 'adventurous', 'intellectual'],
            'conscientiousness': ['organized', 'disciplined', 'responsible', 'careful', 
                                'thorough', 'reliable', 'punctual', 'methodical', 'diligent'],
            'extraversion': ['outgoing', 'sociable', 'energetic', 'talkative', 'assertive', 
                           'enthusiastic', 'gregarious', 'confident', 'active'],
            'agreeableness': ['kind', 'cooperative', 'trusting', 'helpful', 'compassionate', 
                            'generous', 'forgiving', 'sympathetic', 'warm'],
            'neuroticism': ['anxious', 'worried', 'nervous', 'moody', 'stressed', 
                          'emotional', 'sensitive', 'tense', 'unstable']
        }
        
        # Sentiment analysis patterns
        self.sentiment_patterns = {
            'positive': ['excellent', 'amazing', 'wonderful', 'great', 'fantastic', 'brilliant'],
            'negative': ['terrible', 'awful', 'horrible', 'bad', 'disappointing', 'poor']
        }
    
    def extract_traits_from_text(self, text: str) -> Dict[str, float]:
        """Extract personality traits from text using keyword matching and sentiment analysis"""
        text_lower = text.lower()
        traits = {trait: 0.0 for trait in self.trait_keywords.keys()}
        
        # Count keyword occurrences
        for trait, keywords in self.trait_keywords.items():
            count = sum(text_lower.count(keyword) for keyword in keywords)
            traits[trait] = min(count / len(keywords), 1.0)  # Normalize to 0-1
        
        # Add sentiment-based adjustments
        blob = TextBlob(text)
        sentiment = blob.sentiment.polarity
        
        # Adjust traits based on sentiment
        if sentiment > 0.1:
            traits['extraversion'] += 0.2
            traits['agreeableness'] += 0.2
        elif sentiment < -0.1:
            traits['neuroticism'] += 0.2
        
        # Normalize all traits to 0-1 range
        for trait in traits:
            traits[trait] = min(traits[trait], 1.0)
        
        return traits
    
    def extract_traits_from_entity_context(self, entity_text: str, full_text: str) -> Dict[str, float]:
        """Extract personality traits for a specific entity based on surrounding context"""
        # Find sentences containing the entity
        sentences = nltk.sent_tokenize(full_text)
        entity_sentences = [sent for sent in sentences if entity_text.lower() in sent.lower()]
        
        if not entity_sentences:
            return self.extract_traits_from_text(entity_text)
        
        # Combine all sentences mentioning the entity
        entity_context = ' '.join(entity_sentences)
        return self.extract_traits_from_text(entity_context)

class KnowledgeGraphExtractor:
    """Main class for extracting knowledge graphs from text documents"""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize the knowledge graph extractor"""
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"Model {model_name} not found. Please install it using:")
            print(f"python -m spacy download {model_name}")
            raise
        
        self.personality_extractor = PersonalityExtractor()
        self.entities = []
        self.relations = []
        self.graph = nx.MultiDiGraph()
        
    def extract_entities(self, text: str) -> List[Entity]:
        """Extract entities using spaCy NER"""
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            # Extract personality traits for person entities
            personality_traits = {}
            if ent.label_ == "PERSON":
                personality_traits = self.personality_extractor.extract_traits_from_entity_context(
                    ent.text, text
                )
            
            entity = Entity(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
                confidence=1.0,  # spaCy doesn't provide confidence scores
                personality_traits=personality_traits
            )
            entities.append(entity)
        
        self.entities = entities
        return entities
    
    def extract_relations(self, text: str) -> List[Relation]:
        """Extract relations using dependency parsing"""
        doc = self.nlp(text)
        relations = []
        
        # Define relation patterns based on dependency parsing
        for token in doc:
            if token.dep_ in ["nsubj", "nsubjpass"] and token.head.pos_ == "VERB":
                # Subject-Verb-Object pattern
                subject = token.text
                predicate = token.head.lemma_
                
                # Find object
                obj_tokens = [child for child in token.head.children 
                            if child.dep_ in ["dobj", "pobj", "attr"]]
                
                if obj_tokens:
                    obj = obj_tokens[0].text
                    relation = Relation(
                        subject=subject,
                        predicate=predicate,
                        object=obj,
                        confidence=0.8,
                        context=f"{subject} {predicate} {obj}"
                    )
                    relations.append(relation)
            
            # Adjective relations (e.g., "John is tall")
            elif token.dep_ == "attr" and token.head.pos_ == "VERB":
                subject_tokens = [child for child in token.head.children 
                                if child.dep_ in ["nsubj", "nsubjpass"]]
                if subject_tokens:
                    subject = subject_tokens[0].text
                    predicate = "is"
                    obj = token.text
                    relation = Relation(
                        subject=subject,
                        predicate=predicate,
                        object=obj,
                        confidence=0.7,
                        context=f"{subject} {predicate} {obj}"
                    )
                    relations.append(relation)
        
        # Extract relations between entity pairs (including non-person entities)
        sentences = nltk.sent_tokenize(text)
        for i, ent1 in enumerate(self.entities):
            for j, ent2 in enumerate(self.entities[i+1:], i+1):
                # Find sentences containing both entities
                for sent in sentences:
                    if ent1.text.lower() in sent.lower() and ent2.text.lower() in sent.lower():
                        # 1) Try to extract a generic predicate from the sentence
                        relation_predicate = self._extract_relation_from_sentence(sent, ent1.text, ent2.text)

                        # 2) If generic is too vague, try to infer based on entity types and keywords
                        inferred_predicate = self._infer_relation_by_types(ent1.label, ent2.label, sent)

                        predicate = inferred_predicate or relation_predicate
                        if predicate:
                            relation = Relation(
                                subject=ent1.text,
                                predicate=predicate,
                                object=ent2.text,
                                confidence=0.6,
                                context=sent
                            )
                            relations.append(relation)
        
        self.relations = relations
        return relations
    
    def _extract_relation_from_sentence(self, sentence: str, entity1: str, entity2: str) -> str:
        """Extract relation predicate from a sentence containing two entities"""
        doc = self.nlp(sentence)
        
        # Find verbs between entities
        entity1_pos = sentence.lower().find(entity1.lower())
        entity2_pos = sentence.lower().find(entity2.lower())
        
        if entity1_pos == -1 or entity2_pos == -1:
            return None
        
        # Find tokens between entities
        start_pos = min(entity1_pos, entity2_pos)
        end_pos = max(entity1_pos + len(entity1), entity2_pos + len(entity2))
        
        for token in doc:
            if start_pos <= token.idx < end_pos and token.pos_ == "VERB":
                return token.lemma_
        
        return "related_to"

    def _infer_relation_by_types(self, label1: str, label2: str, sentence: str) -> str:
        """Infer a more specific predicate based on entity type pairs and sentence keywords"""
        s = sentence.lower()
        pair = (label1, label2)

        def has_any(words):
            return any(w in s for w in words)

        # PERSON -> ORG (employment/affiliation)
        if pair == ("PERSON", "ORG") or pair == ("PERSON", "GPE"):
            if has_any(["work at", "works at", "employed by", "join", "joined", "employee", "researcher at", "professor at"]):
                return "works_at"
            if has_any(["study at", "studies at", "student at"]):
                return "studies_at"

        # ORG -> GPE (location)
        if pair == ("ORG", "GPE"):
            if has_any(["based in", "located in", "headquartered in", "headquarters in"]):
                return "located_in"

        # ORG -> ORG (corporate relationships)
        if pair == ("ORG", "ORG"):
            if has_any(["acquired", "acquires", "bought"]):
                return "acquires"
            if has_any(["subsidiary", "parent company"]):
                return "subsidiary_of"
            if has_any(["partner", "partnership"]):
                return "partners_with"

        # PERSON/ORG -> WORK_OF_ART (authorship/publication)
        if (label1 in ("PERSON", "ORG") and label2 == "WORK_OF_ART"):
            if has_any(["wrote", "authored", "published", "created"]):
                return "authored"
        if (label1 == "WORK_OF_ART" and label2 in ("PERSON", "ORG")):
            if has_any(["wrote", "authored", "published", "created"]):
                return "authored_by"

        # GPE -> GPE (geopolitical containment)
        if pair == ("GPE", "GPE"):
            if has_any(["in", "part of", "within"]):
                return "part_of"

        return None
    
    def build_graph(self) -> nx.MultiDiGraph:
        """Build NetworkX graph from extracted entities and relations"""
        self.graph = nx.MultiDiGraph()
        
        # Add entity nodes
        for entity in self.entities:
            node_data = {
                'type': entity.label,
                'confidence': entity.confidence,
                'personality_traits': entity.personality_traits,
                'text': entity.text
            }
            self.graph.add_node(entity.text, **node_data)
        
        # Add relation edges
        for relation in self.relations:
            if self.graph.has_node(relation.subject) and self.graph.has_node(relation.object):
                edge_data = {
                    'predicate': relation.predicate,
                    'confidence': relation.confidence,
                    'context': relation.context
                }
                self.graph.add_edge(relation.subject, relation.object, **edge_data)
        
        return self.graph
    
    def visualize_with_pyvis(self, output_file: str = "knowledge_graph.html"):
        """Create interactive visualization using Pyvis"""
        try:
            from pyvis.network import Network
        except ImportError:
            print("Pyvis not installed. Please install it using: pip install pyvis")
            return
        
        net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white")
        net.barnes_hut()
        
        # Add nodes
        for node, data in self.graph.nodes(data=True):
            color = self._get_node_color(data.get('type', ''))
            size = 20 + len(data.get('personality_traits', {})) * 5
            
            title = f"Type: {data.get('type', 'Unknown')}\n"
            if data.get('personality_traits'):
                title += "Personality Traits:\n"
                for trait, value in data.get('personality_traits', {}).items():
                    if value > 0.1:  # Only show significant traits
                        title += f"  {trait}: {value:.2f}\n"
            
            net.add_node(node, label=node, color=color, size=size, title=title)
        
        # Add edges
        for edge in self.graph.edges(data=True):
            net.add_edge(edge[0], edge[1], 
                        label=edge[2].get('predicate', ''), 
                        title=edge[2].get('context', ''))
        
        net.save_graph(output_file)
        print(f"Interactive graph saved to {output_file}")
    
    def visualize_with_plotly(self, output_file: str = "knowledge_graph_plotly.html"):
        """Create static visualization using Plotly"""
        try:
            import plotly.graph_objects as go
            import plotly.offline as pyo
        except ImportError:
            print("Plotly not installed. Please install it using: pip install plotly")
            return
        
        # Use spring layout for positioning
        pos = nx.spring_layout(self.graph, k=3, iterations=50)
        
        # Collapse parallel edges (aggregate predicates per (u,v)) to prevent overlap
        aggregated_edges = {}
        for u, v, data in self.graph.edges(data=True):
            key = (u, v)
            if key not in aggregated_edges:
                aggregated_edges[key] = {
                    'predicates': set(),
                    'contexts': []
                }
            if data.get('predicate'):
                aggregated_edges[key]['predicates'].add(data.get('predicate'))
            if data.get('context'):
                aggregated_edges[key]['contexts'].append(data.get('context'))

        # Prepare edge traces from aggregated edges
        edge_x = []
        edge_y = []
        edge_info = []
        label_x = []
        label_y = []
        label_text = []

        for (u, v), meta in aggregated_edges.items():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

            predicates = sorted(list(meta['predicates'])) if meta['predicates'] else ['related_to']
            predicate_label = " | ".join(predicates)
            hover_context = ("\n\n".join(meta['contexts'][:3])) if meta['contexts'] else ""
            edge_info.append(f"{u} → {v}: {predicate_label}\n{hover_context}")

            # Midpoint label
            label_x.append((x0 + x1) / 2)
            label_y.append((y0 + y1) / 2)
            label_text.append(predicate_label)
        
        edge_trace = go.Scatter(x=edge_x, y=edge_y,
                               line=dict(width=2, color='#888'),
                               hoverinfo='text',
                               hovertext=edge_info,
                               mode='lines')
        
        # Edge label trace (predicate text at midpoints)
        edge_label_trace = go.Scatter(x=label_x, y=label_y,
                                      mode='text',
                                      text=label_text,
                                      textposition='middle center',
                                      hoverinfo='none',
                                      textfont=dict(color='#555', size=12))
        
        # Prepare node traces
        node_x = []
        node_y = []
        node_text = []
        node_info = []
        node_colors = []
        
        for node, data in self.graph.nodes(data=True):
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node)
            
            info = f"Type: {data.get('type', 'Unknown')}<br>"
            if data.get('personality_traits'):
                info += "Personality Traits:<br>"
                for trait, value in data.get('personality_traits', {}).items():
                    if value > 0.1:
                        info += f"  {trait}: {value:.2f}<br>"
            
            node_info.append(info)
            node_colors.append(self._get_node_color(data.get('type', '')))
        
        node_trace = go.Scatter(x=node_x, y=node_y,
                               mode='markers+text',
                               hoverinfo='text',
                               text=node_text,
                               textposition="middle center",
                               hovertext=node_info,
                               marker=dict(size=20,
                                         color=node_colors,
                                         line=dict(width=2)))
        
        fig = go.Figure(data=[edge_trace, edge_label_trace, node_trace],
                       layout=go.Layout(title='Knowledge Graph with Personality Traits',
                                      titlefont_size=16,
                                      showlegend=False,
                                      hovermode='closest',
                                      margin=dict(b=20,l=5,r=5,t=40),
                                      annotations=[ dict(
                                          text="Interactive Knowledge Graph",
                                          showarrow=False,
                                          xref="paper", yref="paper",
                                          x=0.005, y=-0.002,
                                          xanchor='left', yanchor='bottom',
                                          font=dict(color='black', size=12)
                                      )],
                                      xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                      yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
        
        pyo.plot(fig, filename=output_file, auto_open=False)
        print(f"Plotly graph saved to {output_file}")
    
    def _get_node_color(self, entity_type: str) -> str:
        """Get color for node based on entity type"""
        color_map = {
            'PERSON': '#FF6B6B',
            'ORG': '#4ECDC4',
            'GPE': '#45B7D1',
            'LOC': '#96CEB4',
            'EVENT': '#FFEAA7',
            'WORK_OF_ART': '#DDA0DD',
            'LAW': '#98D8C8',
            'LANGUAGE': '#F7DC6F',
            'DATE': '#BB8FCE',
            'TIME': '#85C1E9',
            'MONEY': '#F8C471',
            'PERCENT': '#82E0AA',
            'QUANTITY': '#F1948A',
            'ORDINAL': '#D7BDE2',
            'CARDINAL': '#A9DFBF'
        }
        return color_map.get(entity_type, '#95A5A6')
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph"""
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'entity_types': Counter([data.get('type', 'Unknown') for _, data in self.graph.nodes(data=True)]),
            'relation_types': Counter([data.get('predicate', 'Unknown') for _, _, data in self.graph.edges(data=True)]),
            'personality_traits': defaultdict(int)
        }
        
        # Count personality traits
        for _, data in self.graph.nodes(data=True):
            for trait, value in data.get('personality_traits', {}).items():
                if value > 0.1:
                    stats['personality_traits'][trait] += 1
        
        return stats
    
    def export_to_json(self, output_file: str = "knowledge_graph.json"):
        """Export knowledge graph to JSON format"""
        graph_data = {
            'nodes': [],
            'edges': [],
            'statistics': self.get_graph_statistics()
        }
        
        # Export nodes
        for node, data in self.graph.nodes(data=True):
            node_data = {
                'id': node,
                'type': data.get('type', 'Unknown'),
                'confidence': data.get('confidence', 1.0),
                'personality_traits': data.get('personality_traits', {}),
                'text': data.get('text', node)
            }
            graph_data['nodes'].append(node_data)
        
        # Export edges
        for edge in self.graph.edges(data=True):
            edge_data = {
                'source': edge[0],
                'target': edge[1],
                'predicate': edge[2].get('predicate', ''),
                'confidence': edge[2].get('confidence', 1.0),
                'context': edge[2].get('context', '')
            }
            graph_data['edges'].append(edge_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
        
        print(f"Knowledge graph exported to {output_file}")
    
    def process_document(self, text: str) -> nx.MultiDiGraph:
        """Complete pipeline for processing a text document"""
        print("Extracting entities...")
        entities = self.extract_entities(text)
        print(f"Found {len(entities)} entities")
        
        print("Extracting relations...")
        relations = self.extract_relations(text)
        print(f"Found {len(relations)} relations")
        
        print("Building knowledge graph...")
        graph = self.build_graph()
        print(f"Graph built with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges")
        
        return graph

def main():
    """Example usage of the KnowledgeGraphExtractor"""
    # Sample text for demonstration
    sample_text = """
    John Smith is a creative and innovative software engineer who works at TechCorp. 
    He is known for being outgoing and sociable, often organizing team events. 
    John is also very organized and methodical in his approach to coding. 
    He frequently collaborates with Sarah Johnson, who is a brilliant data scientist. 
    Sarah is known for her analytical thinking and attention to detail. 
    She works closely with John on machine learning projects. 
    Both John and Sarah are passionate about artificial intelligence and often 
    discuss new research papers together. They have published several papers 
    on neural networks and deep learning. The company TechCorp is located in 
    San Francisco and specializes in AI solutions.
    """
    
    # Initialize extractor
    extractor = KnowledgeGraphExtractor()
    
    # Process document
    graph = extractor.process_document(sample_text)
    
    # Get statistics
    stats = extractor.get_graph_statistics()
    print("\nGraph Statistics:")
    print(f"Nodes: {stats['num_nodes']}")
    print(f"Edges: {stats['num_edges']}")
    print(f"Entity Types: {dict(stats['entity_types'])}")
    print(f"Relation Types: {dict(stats['relation_types'])}")
    print(f"Personality Traits Found: {dict(stats['personality_traits'])}")
    
    # Visualize
    extractor.visualize_with_pyvis("sample_knowledge_graph.html")
    extractor.visualize_with_plotly("sample_knowledge_graph_plotly.html")
    
    # Export to JSON
    extractor.export_to_json("sample_knowledge_graph.json")

if __name__ == "__main__":
    main()
