#!/usr/bin/env python3
"""
Advanced Knowledge Graph Analysis Script

This script provides advanced analysis capabilities for knowledge graphs,
including personality trait analysis, graph metrics, and comparative analysis.
"""

import json
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import numpy as np
from knowledge_graph_extractor import KnowledgeGraphExtractor
from sample_texts import SAMPLE_TEXTS

class KnowledgeGraphAnalyzer:
    """Advanced analyzer for knowledge graphs with personality traits"""
    
    def __init__(self, graph: nx.MultiDiGraph):
        self.graph = graph
        self.personality_stats = self._calculate_personality_stats()
        self.graph_metrics = self._calculate_graph_metrics()
    
    def _calculate_personality_stats(self) -> dict:
        """Calculate personality trait statistics"""
        stats = {
            'trait_distribution': defaultdict(int),
            'entity_traits': {},
            'trait_correlations': defaultdict(list)
        }
        
        for node, data in self.graph.nodes(data=True):
            traits = data.get('personality_traits', {})
            if traits:
                stats['entity_traits'][node] = traits
                for trait, value in traits.items():
                    if value > 0.1:  # Only count significant traits
                        stats['trait_distribution'][trait] += 1
                        stats['trait_correlations'][trait].append(value)
        
        return stats
    
    def _calculate_graph_metrics(self) -> dict:
        """Calculate various graph metrics"""
        metrics = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'average_clustering': nx.average_clustering(self.graph.to_undirected()),
            'connected_components': nx.number_connected_components(self.graph.to_undirected())
        }
        
        # Calculate centrality measures
        if self.graph.number_of_nodes() > 0:
            metrics['degree_centrality'] = nx.degree_centrality(self.graph)
            metrics['betweenness_centrality'] = nx.betweenness_centrality(self.graph)
            metrics['closeness_centrality'] = nx.closeness_centrality(self.graph)
        
        return metrics
    
    def analyze_personality_patterns(self) -> dict:
        """Analyze personality patterns in the graph"""
        patterns = {
            'most_common_traits': Counter(self.personality_stats['trait_distribution']),
            'trait_averages': {},
            'personality_clusters': defaultdict(list)
        }
        
        # Calculate average trait values
        for trait, values in self.personality_stats['trait_correlations'].items():
            patterns['trait_averages'][trait] = np.mean(values)
        
        # Group entities by dominant traits
        for entity, traits in self.personality_stats['entity_traits'].items():
            dominant_trait = max(traits.items(), key=lambda x: x[1])[0]
            patterns['personality_clusters'][dominant_trait].append(entity)
        
        return patterns
    
    def find_personality_relationships(self) -> dict:
        """Find relationships between entities with personality traits"""
        relationships = {
            'trait_similarities': [],
            'complementary_traits': [],
            'personality_conflicts': []
        }
        
        entities_with_traits = list(self.personality_stats['entity_traits'].keys())
        
        for i, entity1 in enumerate(entities_with_traits):
            for entity2 in entities_with_traits[i+1:]:
                traits1 = self.personality_stats['entity_traits'][entity1]
                traits2 = self.personality_stats['entity_traits'][entity2]
                
                # Calculate trait similarity
                similarity = self._calculate_trait_similarity(traits1, traits2)
                relationships['trait_similarities'].append({
                    'entity1': entity1,
                    'entity2': entity2,
                    'similarity': similarity
                })
                
                # Check for complementary traits
                if self._are_traits_complementary(traits1, traits2):
                    relationships['complementary_traits'].append({
                        'entity1': entity1,
                        'entity2': entity2,
                        'traits1': traits1,
                        'traits2': traits2
                    })
        
        return relationships
    
    def _calculate_trait_similarity(self, traits1: dict, traits2: dict) -> float:
        """Calculate similarity between two trait dictionaries"""
        common_traits = set(traits1.keys()) & set(traits2.keys())
        if not common_traits:
            return 0.0
        
        similarities = []
        for trait in common_traits:
            diff = abs(traits1[trait] - traits2[trait])
            similarities.append(1 - diff)  # Higher similarity for smaller differences
        
        return np.mean(similarities)
    
    def _are_traits_complementary(self, traits1: dict, traits2: dict) -> bool:
        """Check if two sets of traits are complementary"""
        # Simple heuristic: if one is high in extraversion and other in conscientiousness
        if (traits1.get('extraversion', 0) > 0.5 and traits2.get('conscientiousness', 0) > 0.5) or \
           (traits2.get('extraversion', 0) > 0.5 and traits1.get('conscientiousness', 0) > 0.5):
            return True
        return False
    
    def generate_analysis_report(self) -> str:
        """Generate a comprehensive analysis report"""
        report = []
        report.append("=" * 60)
        report.append("KNOWLEDGE GRAPH ANALYSIS REPORT")
        report.append("=" * 60)
        
        # Graph metrics
        report.append(f"\nGRAPH METRICS:")
        report.append(f"  Nodes: {self.graph_metrics['num_nodes']}")
        report.append(f"  Edges: {self.graph_metrics['num_edges']}")
        report.append(f"  Density: {self.graph_metrics['density']:.3f}")
        report.append(f"  Average Clustering: {self.graph_metrics['average_clustering']:.3f}")
        report.append(f"  Connected Components: {self.graph_metrics['connected_components']}")
        
        # Personality analysis
        patterns = self.analyze_personality_patterns()
        report.append(f"\nPERSONALITY ANALYSIS:")
        report.append(f"  Most Common Traits: {dict(patterns['most_common_traits'])}")
        report.append(f"  Average Trait Values:")
        for trait, avg in patterns['trait_averages'].items():
            report.append(f"    {trait}: {avg:.3f}")
        
        # Entity analysis
        report.append(f"\nENTITY ANALYSIS:")
        for entity, traits in self.personality_stats['entity_traits'].items():
            report.append(f"  {entity}:")
            for trait, value in traits.items():
                if value > 0.1:
                    report.append(f"    {trait}: {value:.3f}")
        
        # Relationship analysis
        relationships = self.find_personality_relationships()
        report.append(f"\nRELATIONSHIP ANALYSIS:")
        report.append(f"  Trait Similarities:")
        for rel in relationships['trait_similarities'][:5]:  # Top 5
            report.append(f"    {rel['entity1']} ↔ {rel['entity2']}: {rel['similarity']:.3f}")
        
        if relationships['complementary_traits']:
            report.append(f"  Complementary Traits:")
            for rel in relationships['complementary_traits']:
                report.append(f"    {rel['entity1']} ↔ {rel['entity2']}")
        
        return "\n".join(report)

def analyze_sample_texts():
    """Analyze all sample texts and generate comparative analysis"""
    results = {}
    
    print("Analyzing sample texts...")
    print("=" * 50)
    
    for name, text in SAMPLE_TEXTS.items():
        print(f"Processing {name}...")
        
        # Extract knowledge graph
        extractor = KnowledgeGraphExtractor()
        graph = extractor.process_document(text)
        
        # Analyze the graph
        analyzer = KnowledgeGraphAnalyzer(graph)
        results[name] = {
            'graph': graph,
            'analyzer': analyzer,
            'stats': analyzer.graph_metrics,
            'personality_patterns': analyzer.analyze_personality_patterns()
        }
        
        print(f"  Nodes: {graph.number_of_nodes()}, Edges: {graph.number_of_edges()}")
    
    # Generate comparative analysis
    print("\n" + "=" * 60)
    print("COMPARATIVE ANALYSIS")
    print("=" * 60)
    
    # Compare graph sizes
    print("\nGraph Sizes:")
    for name, result in results.items():
        print(f"  {name}: {result['stats']['num_nodes']} nodes, {result['stats']['num_edges']} edges")
    
    # Compare personality traits
    print("\nPersonality Trait Distribution:")
    trait_totals = defaultdict(int)
    for name, result in results.items():
        patterns = result['personality_patterns']
        for trait, count in patterns['most_common_traits'].items():
            trait_totals[trait] += count
    
    for trait, total in sorted(trait_totals.items(), key=lambda x: x[1], reverse=True):
        print(f"  {trait}: {total}")
    
    # Generate individual reports
    print("\nGenerating individual analysis reports...")
    for name, result in results.items():
        report = result['analyzer'].generate_analysis_report()
        filename = f"analysis_report_{name}.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"ANALYSIS REPORT FOR: {name.upper()}\n")
            f.write(report)
        print(f"  Report saved: {filename}")
    
    return results

def main():
    """Main function"""
    print("Advanced Knowledge Graph Analysis")
    print("=" * 40)
    print("1. Analyze sample texts")
    print("2. Analyze custom text")
    print("3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        analyze_sample_texts()
    elif choice == "2":
        text = input("Enter your text: ").strip()
        if text:
            extractor = KnowledgeGraphExtractor()
            graph = extractor.process_document(text)
            analyzer = KnowledgeGraphAnalyzer(graph)
            report = analyzer.generate_analysis_report()
            print(report)
            
            # Save report
            with open("custom_analysis_report.txt", 'w', encoding='utf-8') as f:
                f.write("CUSTOM TEXT ANALYSIS REPORT\n")
                f.write(report)
            print("\nReport saved: custom_analysis_report.txt")
    elif choice == "3":
        print("Goodbye!")
    else:
        print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
