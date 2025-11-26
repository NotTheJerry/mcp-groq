Asistente con Tool Calling (MCP + Groq)

¿Qué hace?

Implementa un asistente de responde preguntas sobre:

Políticas internas (ej. vacaciones, licencias) consultando una base de conocimiento privada (kb.json).

Conocimiento general sin necesidad de herramientas externas.

Arquitectura y Componentes Clave

La aplicación se basa en la técnica de Tool Calling (Llamada a Herramientas) y se estructura en tres componentes principales:

Cliente (client.py): Actúa como orquestador. Recibe la consulta, interactúa con el LLM (Groq) y, si el LLM decide usar una herramienta, gestiona la comunicación con el Servidor MCP.

LLM (Groq - llama-3.1-8b-instant): Proporciona la inteligencia. Decide cuándo es necesario utilizar la herramienta externa basándose en una Instrucción del Sistema explícita que define su rol como experto en RR.HH. Se utiliza Groq por su alta velocidad y baja latencia.

Servidor MCP (server.py): Un microservicio simple que expone una función Python, @mcp.tool(get_knowledge_base), como una API remota. Su única tarea es buscar y devolver el contenido completo de la base de conocimiento (kb.json) cuando es llamado.

El Flujo

El LLM determina si la consulta requiere datos internos. Si es así, realiza una petición de herramienta. El Cliente intercepta esta petición, la ejecuta a través del Servidor MCP, y pasa el resultado (el contenido de la KB) de vuelta al LLM para que genere la respuesta final al usuario.