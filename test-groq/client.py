import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

import nest_asyncio
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

# Apply nest_asyncio to allow nested event loops (needed for Jupyter/IPython)
nest_asyncio.apply()

# Load environment variables. Assumes .env is in the parent directory.
load_dotenv("../.env")


class MCPOpenAIClient:
    """
    Client for interacting with Groq/OpenAI-compatible models using MCP tools.
    
    This client is configured to use Groq's API endpoint (for free, fast access) 
    but utilizes the standard OpenAI Python SDK, as Groq mimics the OpenAI API structure.
    """

    # CAMBIO: Usamos el modelo Llama 3.1 más reciente compatible con Groq.
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        """Initialize the Groq/OpenAI MCP client.

        Args:
            model: The LLM model to use (e.g., 'llama-3.1-8b-instant' for Groq).
        """
        
        # --- CONFIGURACIÓN PARA GROQ (API GRATUITA) ---
        groq_api_key = os.getenv("GROQ_API_KEY")
        
        if not groq_api_key:
             # Usamos el error de tipo ValueError que ya incluimos para manejar la configuración.
             raise ValueError("GROQ_API_KEY no encontrada. Por favor, define la clave GROQ_API_KEY en tu archivo ../.env")

        self.openai_client = AsyncOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_api_key
        )
        # ---------------------------------------------
        
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.model = model
        self.stdio: Optional[Any] = None
        self.write: Optional[Any] = None


    async def connect_to_server(self, server_script_path: str = "server.py"):
        """Connect to an MCP server.

        Args:
            server_script_path: Path to the server script.
        """
        # Server configuration
        server_params = StdioServerParameters(
            command="python",
            args=[server_script_path],
        )

        # Connect to the server
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        self.stdio, self.write = stdio_transport
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(self.stdio, self.write)
        )

        # Initialize the connection
        await self.session.initialize()

        # List available tools
        tools_result = await self.session.list_tools()
        print("\nConnected to server with tools:")
        for tool in tools_result.tools:
            print(f"  - {tool.name}: {tool.description}")

    async def get_mcp_tools(self) -> List[Dict[str, Any]]:
        """Get available tools from the MCP server in OpenAI format.

        Returns:
            A list of tools in OpenAI format.
        """
        tools_result = await self.session.list_tools()
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.inputSchema,
                },
            }
            for tool in tools_result.tools
        ]

    async def process_query(self, query: str) -> str:
        """Process a query using the LLM and available MCP tools.

        Args:
            query: The user query.

        Returns:
            The response from the LLM.
        """
        # Get available tools
        tools = await self.get_mcp_tools()
        
        # --- NUEVO: Instrucción del sistema para guiar al modelo ---
        system_instruction = (
            "Eres un asistente de recursos humanos experto. Tu única herramienta es 'get_knowledge_base', "
            "la cual contiene información sobre políticas internas de la empresa (vacaciones, salarios, etc.). "
            "USA ESTA HERRAMIENTA SOLO cuando la pregunta esté CLARAMENTE relacionada con las políticas internas. "
            "Para preguntas de conocimiento general (historia, ciencia, etc.), responde directamente sin usar herramientas."
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": query}
        ]
        # ------------------------------------------------------------

        # Initial LLM API call
        response = await self.openai_client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        # Get assistant's response
        assistant_message = response.choices[0].message

        # Initialize conversation with user query and assistant response
        # La instrucción del sistema se mantiene en el contexto de 'messages' para la segunda llamada
        messages = messages + [assistant_message]

        # Handle tool calls if present
        if assistant_message.tool_calls:
            print(f"\n[INFO] LLM decidió llamar a la herramienta: {assistant_message.tool_calls[0].function.name}")
            
            # Process each tool call
            for tool_call in assistant_message.tool_calls:
                # Execute tool call
                arguments = json.loads(tool_call.function.arguments)
                
                result = await self.session.call_tool(
                    tool_call.function.name,
                    arguments=arguments,
                )

                # Add tool response to conversation
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        # MCP results are wrapped in content[0].text
                        "content": result.content[0].text, 
                    }
                )

            # Get final response from the LLM with tool results
            final_response = await self.openai_client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="none",  # Don't allow more tool calls
            )
            
            # The final response from the LLM
            return final_response.choices[0].message.content

        # No tool calls, just return the direct response
        return assistant_message.content

    async def cleanup(self):
        """Clean up resources."""
        await self.exit_stack.aclose()


async def main():
    """Main entry point for the client."""
    
    # 1. Verifica si necesitas cambiar la ruta al servidor si no están en el mismo directorio.
    server_path = "server.py" 
    
    client = MCPOpenAIClient(model="llama-3.1-8b-instant")
    await client.connect_to_server(server_path)

    # Lista de consultas a procesar
    queries = [
        # 1. Pregunta Genérica (NO debe usar la herramienta)
        ("Explica brevemente qué es el tool calling en LLMs.", "General"),
        
        # 2. Pregunta de KB (Debe usar la herramienta: get_knowledge_base)
        ("¿Cuál es la política de vacaciones?", "Tool - Vacaciones"),

        # 3. Pregunta de KB (Debe usar la herramienta: get_knowledge_base)
        ("¿Cuántos días de baja por enfermedad tengo al año según la base de datos?", "Tool - Baja por Enfermedad"),
        
        # 4. Pregunta de Conocimiento General (NO debe usar la herramienta)
        ("¿Quién inventó Python y cuándo?", "General - Historia de Python"),
    ]

    for i, (query, title) in enumerate(queries, 1):
        print(f"\n--- Consulta {i} ({title}) ---")
        print(f"Query: {query}")
        
        try:
            response = await client.process_query(query)
            print(f"Response: {response}")
        except Exception as e:
            print(f"Ocurrió un error al procesar la query: {e}")
            print("Verifica la compatibilidad del modelo y si el servidor está funcionando correctamente.")

    await client.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ValueError as e:
        print(f"\n--- ERROR DE CONFIGURACIÓN ---")
        print(e)
        print("Por favor, soluciona este error antes de continuar.")
    except Exception as e:
        # Esto capturaría errores como McpError u otros errores no relacionados con la configuración
        print(f"\n--- ERROR CRÍTICO ---")
        print(f"Ocurrió un error inesperado: {e}")