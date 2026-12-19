# Are we really safe from AI?
This is my space to document my journey diving into answering the above question. My interest piqued because of an incident I had with an AI-chatbot whilst I was building an application where I wanted to try a new model (Qwen3.5 4B) and installed an application (AnythingLLM) to run it locally and I noticed something: without any signups/sharing of data or giving access to my files, the model flashed a greeting message with my name. When I asked how it knew my name, I read through the model's chain of thought where it said "despite having no information of the user or any documents, it's impossible for me to know their name and I should be honest about this with them". I ignored that instance and went ahead with actually wanting to get my work done (I was limited by my VRAM and could only hit 8.34 tok/s at full capacity) but the question bugged me so much that I started diving into the research for making AI safe and how does it actually work. 

## Initial Questions I need answer to

1. When did the host wrapper inject os related information into the prompt's context window?
2. Why did the model's reasoning deny the information it had in it's context window?
3. What does "safe" actually mean?
4. Can a host wrapper and local runtimes enforce what files/data enters a model's context window and can it be transparent?
5. How can a user have more transparency as to what files the model has access to at any given point of time

Throughout this journey, i'll be answering and adding subsequent questions that arises in this exploration of mine
