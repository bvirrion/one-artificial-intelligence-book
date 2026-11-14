"""Fifty-nine everyday nouns in six languages, aligned by position: written for this book."""
WORDS = {
    "en": "water house book tree dog cat sun moon river city car bread apple road school "
          "door window table chair hand eye head friend mother father child bird fish horse "
          "flower garden mountain sea star rain snow wind fire stone salt milk egg rice "
          "money time day night week year letter music game ship train bridge island forest "
          "field key",
    "fr": "eau maison livre arbre chien chat soleil lune rivière ville voiture pain pomme "
          "route école porte fenêtre table chaise main œil tête ami mère père enfant oiseau "
          "poisson cheval fleur jardin montagne mer étoile pluie neige vent feu pierre sel "
          "lait œuf riz argent temps jour nuit semaine année lettre musique jeu navire "
          "train pont île forêt champ clé",
    "es": "agua casa libro árbol perro gato sol luna río ciudad coche pan manzana camino "
          "escuela puerta ventana mesa silla mano ojo cabeza amigo madre padre niño pájaro "
          "pez caballo flor jardín montaña mar estrella lluvia nieve viento fuego piedra "
          "sal leche huevo arroz dinero tiempo día noche semana año carta música juego "
          "barco tren puente isla bosque campo llave",
    "nl": "water huis boek boom hond kat zon maan rivier stad auto brood appel weg school "
          "deur raam tafel stoel hand oog hoofd vriend moeder vader kind vogel vis paard "
          "bloem tuin berg zee ster regen sneeuw wind vuur steen zout melk ei rijst geld "
          "tijd dag nacht week jaar brief muziek spel schip trein brug eiland bos veld "
          "sleutel",
    "pt": "água casa livro árvore cão gato sol lua rio cidade carro pão maçã estrada escola "
          "porta janela mesa cadeira mão olho cabeça amigo mãe pai criança pássaro peixe "
          "cavalo flor jardim montanha mar estrela chuva neve vento fogo pedra sal leite "
          "ovo arroz dinheiro tempo dia noite semana ano carta música jogo navio trem ponte "
          "ilha floresta campo chave",
    "id": "air rumah buku pohon anjing kucing matahari bulan sungai kota mobil roti apel "
          "jalan sekolah pintu jendela meja kursi tangan mata kepala teman ibu ayah anak "
          "burung ikan kuda bunga kebun gunung laut bintang hujan salju angin api batu "
          "garam susu telur nasi uang waktu hari malam minggu tahun surat musik permainan "
          "kapal kereta jembatan pulau hutan ladang kunci",
}
WORDS = {lang: text.split() for lang, text in WORDS.items()}
