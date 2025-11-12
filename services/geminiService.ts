import { GoogleGenAI, Modality } from "@google/genai";
import { VoiceOption } from '../types';

if (!process.env.API_KEY) {
    throw new Error("API_KEY environment variable not set");
}

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

interface CharacterVoices {
    [key: string]: VoiceOption;
}

export interface GeneratedSpeech {
    character: string;
    dialogue: string;
    audioSrc: string;
}

// Helper to decode base64
function decode(base64: string): Uint8Array {
    const binaryString = atob(base64);
    const len = binaryString.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes;
}

// Helper to encode to base64
function encode(bytes: Uint8Array): string {
    let binary = '';
    const len = bytes.byteLength;
    for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

function writeString(view: DataView, offset: number, string: string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}

// Helper to create a WAV file from raw PCM data
function createWavFile(pcmData: Uint8Array): Uint8Array {
    const sampleRate = 24000;
    const numChannels = 1;
    const bitsPerSample = 16;

    const dataSize = pcmData.length;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);

    // RIFF header
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + dataSize, true);
    writeString(view, 8, 'WAVE');

    // fmt sub-chunk
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true); // Subchunk1Size
    view.setUint16(20, 1, true); // AudioFormat (PCM)
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * numChannels * (bitsPerSample / 8), true); // ByteRate
    view.setUint16(32, numChannels * (bitsPerSample / 8), true); // BlockAlign
    view.setUint16(34, bitsPerSample, true);

    // data sub-chunk
    writeString(view, 36, 'data');
    view.setUint32(40, dataSize, true);

    // Write PCM data
    const wavBytes = new Uint8Array(buffer);
    wavBytes.set(pcmData, 44);
    
    return wavBytes;
}

export async function generateSpeech(
    text: string, 
    characterVoices: CharacterVoices, 
    onProgress: (current: number, total: number) => void
): Promise<GeneratedSpeech[]> {
  try {
    const lines = text.split('\n').filter(line => line.trim() !== '');
    if (lines.length === 0) {
        throw new Error("Введите текст для озвучивания.");
    }

    const dialogueParts = lines.map(line => {
        const match = line.match(/^([^:]+):\s*(.*)/);
        if (match && match[1] && match[2]) {
            const character = match[1].trim();
            const dialogue = match[2].trim().replace(/\(.*?\)/g, '').trim();
            if (characterVoices[character] && dialogue) {
                return { character, dialogue };
            }
        }
        return null;
    }).filter((part): part is { character: string; dialogue: string; } => part !== null);

    const totalParts = dialogueParts.length;
    if (totalParts === 0) {
        throw new Error("Нет подходящего текста для озвучивания. Убедитесь, что используется формат 'Имя: Текст' и есть текст вне скобок.");
    }

    onProgress(0, totalParts);
    
    const results: GeneratedSpeech[] = [];
    let completedParts = 0;

    for (const part of dialogueParts) {
        const { character, dialogue } = part;
        const voice = characterVoices[character];

        try {
            const response = await ai.models.generateContent({
                model: "gemini-2.5-flash-preview-tts",
                contents: [{ parts: [{ text: dialogue }] }],
                config: {
                    responseModalities: [Modality.AUDIO],
                    speechConfig: {
                        voiceConfig: {
                            prebuiltVoiceConfig: { voiceName: voice },
                        },
                    },
                },
            });

            const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
            if (base64Audio) {
                const pcmData = decode(base64Audio);
                const wavFileBytes = createWavFile(pcmData);
                const finalBase64 = encode(wavFileBytes);
                const audioSrc = `data:audio/wav;base64,${finalBase64}`;
                results.push({ character, dialogue, audioSrc });
                completedParts++;
                onProgress(completedParts, totalParts);
            }
        } catch (e) {
            console.error(`Ошибка при генерации аудио для "${dialogue}":`, e);
        }
    }
    
    if (results.length === 0) {
         throw new Error("Не удалось сгенерировать аудио ни для одной из реплик. Проверьте консоль на наличие ошибок API.");
    }

    return results;

  } catch (error) {
    console.error("Ошибка при генерации речи:", error);
    if (error instanceof Error) {
        return Promise.reject(error.message);
    }
    return Promise.reject("Произошла неизвестная ошибка при обращении к Gemini API.");
  }
}