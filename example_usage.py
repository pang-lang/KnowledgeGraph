#!/usr/bin/env python3
"""
Example usage script for Knowledge Graph Extraction with Personality Trait Modeling

This script demonstrates how to use the KnowledgeGraphExtractor to process text documents
and create knowledge graphs with personality trait modeling.
"""

import os
import sys
import json
from typing import Optional
from knowledge_graph_extractor import KnowledgeGraphExtractor
from evaluation import evaluate_all

def process_text_file(file_path: str, output_dir: str = "output", gold_json: Optional[str] = None):
    """Process a text file and generate knowledge graph visualizations"""
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Read the text file
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        return
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    
    print(f"Processing file: {file_path}")
    print(f"Text length: {len(text)} characters")
    
    # Initialize the extractor
    try:
        extractor = KnowledgeGraphExtractor()
    except Exception as e:
        print(f"Error initializing extractor: {e}")
        print("Make sure you have installed the required dependencies and spaCy model:")
        print("pip install -r requirements.txt")
        print("python -m spacy download en_core_web_sm")
        return
    
    # Process the document
    graph = extractor.process_document(text)
    
    # Get statistics
    stats = extractor.get_graph_statistics()
    print("\n" + "="*50)
    print("KNOWLEDGE GRAPH STATISTICS")
    print("="*50)
    print(f"Number of nodes: {stats['num_nodes']}")
    print(f"Number of edges: {stats['num_edges']}")
    print(f"Entity types: {dict(stats['entity_types'])}")
    print(f"Relation types: {dict(stats['relation_types'])}")
    print(f"Personality traits found: {dict(stats['personality_traits'])}")
    
    # Generate output files
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    
    # Visualizations
    pyvis_file = os.path.join(output_dir, f"{base_name}_pyvis.html")
    plotly_file = os.path.join(output_dir, f"{base_name}_plotly.html")
    json_file = os.path.join(output_dir, f"{base_name}_graph.json")
    
    print(f"\nGenerating visualizations...")
    extractor.visualize_with_pyvis(pyvis_file)
    extractor.visualize_with_plotly(plotly_file)
    extractor.export_to_json(json_file)

    # Optional evaluation against gold JSON
    if gold_json and os.path.exists(gold_json):
        try:
            results = evaluate_all(gold_json, json_file)
            eval_file = os.path.join(output_dir, f"{base_name}_evaluation.json")
            with open(eval_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
            print(f"\nEvaluation completed against gold: {gold_json}")
            print(f"  - Metrics saved to: {eval_file}")
            # Brief console summary
            ents = results['entities']['exact']
            rels = results['relations']['exact']
            print(f"  Entities (exact)  P: {ents['precision']:.3f} R: {ents['recall']:.3f} F1: {ents['f1']:.3f}")
            print(f"  Relations (exact) P: {rels['precision']:.3f} R: {rels['recall']:.3f} F1: {rels['f1']:.3f}")
        except Exception as e:
            print(f"Evaluation failed: {e}")
    
    print(f"\nOutput files created in '{output_dir}' directory:")
    print(f"  - Interactive graph (Pyvis): {pyvis_file}")
    print(f"  - Static graph (Plotly): {plotly_file}")
    print(f"  - Graph data (JSON): {json_file}")
    
    return graph, stats

def demo_with_sample_text():
    """Demonstrate the system with sample text"""
    
    sample_text = """
    Alex Johnson is an energetic and enthusiastic entrepreneur who founded TechStart Innovations. 
    He is known for his outgoing personality and ability to inspire others. Alex frequently 
    works with Emma Williams, a creative and imaginative UX designer who brings innovative 
    ideas to product development. Emma is recognized for her artistic vision and open-minded 
    approach to design challenges. Both Alex and Emma collaborate with Mark Davis, a reliable 
    and conscientious software engineer who is known for his thorough testing and quality 
    assurance processes. Mark is very organized and methodical in his coding practices. 
    TechStart Innovations is based in San Francisco, California, and focuses on developing 
    mobile applications for healthcare. The team has successfully launched several apps that 
    help patients manage their health conditions. Alex, Emma, and Mark often participate 
    in startup competitions and networking events to promote their company. Their collaborative 
    efforts have resulted in significant user growth and positive reviews for their applications.
    """
    
    print("Running demo with sample text...")
    print("="*50)
    
    # Initialize extractor
    extractor = KnowledgeGraphExtractor()
    
    # Process the sample text
    graph = extractor.process_document(sample_text)
    
    # Get statistics
    stats = extractor.get_graph_statistics()
    print("\n" + "="*50)
    print("DEMO RESULTS")
    print("="*50)
    print(f"Nodes: {stats['num_nodes']}")
    print(f"Edges: {stats['num_edges']}")
    print(f"Entity Types: {dict(stats['entity_types'])}")
    print(f"Relation Types: {dict(stats['relation_types'])}")
    print(f"Personality Traits: {dict(stats['personality_traits'])}")
    
    # Show detailed entity information
    print("\n" + "="*50)
    print("DETAILED ENTITY INFORMATION")
    print("="*50)
    for node, data in graph.nodes(data=True):
        print(f"\nEntity: {node}")
        print(f"  Type: {data.get('type', 'Unknown')}")
        if data.get('personality_traits'):
            print(f"  Personality Traits:")
            for trait, value in data.get('personality_traits', {}).items():
                if value > 0.1:
                    print(f"    {trait}: {value:.2f}")
    
    # Generate visualizations
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    extractor.visualize_with_pyvis(os.path.join(output_dir, "demo_knowledge_graph.html"))
    extractor.visualize_with_plotly(os.path.join(output_dir, "demo_knowledge_graph_plotly.html"))
    extractor.export_to_json(os.path.join(output_dir, "demo_knowledge_graph.json"))
    
    print(f"\nDemo files created in '{output_dir}':")
    print(f"  - demo_knowledge_graph.html (Interactive)")
    print(f"  - demo_knowledge_graph_plotly.html (Static)")
    print(f"  - demo_knowledge_graph.json (Data)")

def main():
    """Main function to handle command line arguments"""
    
    if len(sys.argv) < 2:
        print("Knowledge Graph Extraction with Personality Trait Modeling")
        print("="*60)
        print("Usage:")
        print("  python example_usage.py <text_file> [output_directory] [--gold gold.json]")
        print("  python example_usage.py --demo")
        print("\nExamples:")
        print("  python example_usage.py document.txt")
        print("  python example_usage.py document.txt results/")
        print("  python example_usage.py --demo")
        print("\nFor --demo, the system will run with sample text.")
        return
    
    if sys.argv[1] == "--demo":
        demo_with_sample_text()
    else:
        file_path = sys.argv[1]
        # Parse optional args
        output_dir = "output"
        gold_json = None
        args = sys.argv[2:]
        if len(args) >= 1 and not args[0].startswith("--"):
            output_dir = args[0]
            args = args[1:]
        # Flags
        i = 0
        while i < len(args):
            if args[i] == "--gold" and i + 1 < len(args):
                gold_json = args[i + 1]
                i += 2
            else:
                i += 1
        process_text_file(file_path, output_dir, gold_json)

if __name__ == "__main__":
    main()
