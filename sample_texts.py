"""
Sample text documents for testing the Knowledge Graph Extraction system
"""

# Sample Document 1: Corporate Team Description
CORPORATE_TEAM_TEXT = """
Sarah Mitchell is a highly creative and innovative product manager at InnovateTech Solutions. 
She is known for her outgoing personality and excellent communication skills. Sarah frequently 
collaborates with David Rodriguez, who is a meticulous and organized software architect. 
David is recognized for his attention to detail and methodical approach to system design. 
Both Sarah and David work closely with Lisa Chen, a brilliant data scientist who is known 
for her analytical thinking and collaborative nature. The company InnovateTech Solutions 
is headquartered in Austin, Texas, and specializes in artificial intelligence solutions. 
Sarah, David, and Lisa have successfully launched several AI-powered products together. 
They often organize team-building events and knowledge-sharing sessions to foster innovation 
within the organization. Their collaborative efforts have resulted in multiple patents and 
industry recognition for their groundbreaking work in machine learning and computer vision.
"""

# Sample Document 2: Academic Research Team
ACADEMIC_RESEARCH_TEXT = """
Professor James Thompson is a distinguished researcher at MIT who is known for his 
intellectual curiosity and open-minded approach to scientific inquiry. He frequently 
collaborates with Dr. Maria Santos, a brilliant physicist who is recognized for her 
meticulous experimental design and thorough analysis. Dr. Santos is known for being 
very organized and disciplined in her research methodology. Both researchers work on 
cutting-edge quantum computing projects and have published numerous papers in top-tier 
journals. They often mentor graduate students together and are passionate about advancing 
the field of quantum information science. The Massachusetts Institute of Technology is 
located in Cambridge, Massachusetts, and is renowned for its world-class research facilities. 
Professor Thompson and Dr. Santos have received several prestigious awards for their 
contributions to quantum computing research. Their collaborative work has led to breakthrough 
discoveries in quantum algorithms and quantum error correction.
"""

# Sample Document 3: Healthcare Team
HEALTHCARE_TEAM_TEXT = """
Dr. Amanda Foster is a compassionate and empathetic cardiologist at City General Hospital. 
She is known for her kind and caring approach to patient care and her ability to work 
cooperatively with other medical professionals. Dr. Foster frequently collaborates with 
Dr. Robert Kim, a highly organized and methodical surgeon who is recognized for his 
precision and attention to detail in complex procedures. Dr. Kim is known for being 
very disciplined and thorough in his surgical techniques. Both doctors work together 
on complex cardiac cases and have developed innovative treatment protocols. They often 
participate in medical conferences and continuing education programs to stay current 
with the latest advances in cardiovascular medicine. City General Hospital is located 
in downtown Chicago and serves a diverse patient population. Dr. Foster and Dr. Kim 
have received recognition for their outstanding patient outcomes and their contributions 
to medical research. Their collaborative approach has improved patient care and reduced 
recovery times for cardiac surgery patients.
"""

# Sample Document 4: Technology Startup
STARTUP_TEAM_TEXT = """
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

# Sample Document 5: Educational Institution
EDUCATION_TEAM_TEXT = """
Dr. Patricia Brown is a dedicated and patient mathematics professor at State University. 
She is known for her kind and supportive teaching style and her ability to help students 
understand complex mathematical concepts. Dr. Brown frequently collaborates with Professor 
Michael Wilson, a brilliant and intellectually curious computer science professor who is 
recognized for his innovative research in artificial intelligence. Professor Wilson is 
known for being very organized and systematic in his research approach. Both professors 
work together on interdisciplinary projects that combine mathematics and computer science. 
They often co-teach courses and mentor graduate students in their joint research programs. 
State University is located in a small college town and is known for its strong emphasis 
on undergraduate education and research. Dr. Brown and Professor Wilson have received 
teaching awards and research grants for their collaborative work. Their partnership has 
resulted in several publications and successful student research projects that have been 
presented at national conferences.
"""

# Dictionary of all sample texts
SAMPLE_TEXTS = {
    "corporate_team": CORPORATE_TEAM_TEXT,
    "academic_research": ACADEMIC_RESEARCH_TEXT,
    "healthcare_team": HEALTHCARE_TEAM_TEXT,
    "startup_team": STARTUP_TEAM_TEXT,
    "education_team": EDUCATION_TEAM_TEXT
}

def get_sample_text(text_name: str) -> str:
    """Get a sample text by name"""
    return SAMPLE_TEXTS.get(text_name, "")

def list_available_samples() -> list:
    """List all available sample text names"""
    return list(SAMPLE_TEXTS.keys())

if __name__ == "__main__":
    print("Available sample texts:")
    for name in list_available_samples():
        print(f"  - {name}")
    
    print(f"\nSample text preview (corporate_team):")
    print(CORPORATE_TEAM_TEXT[:200] + "...")
