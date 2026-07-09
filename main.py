import glob
import numpy as np
import tensorflow as tf
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical

# ==============================================================================
# REQUIREMENT 1 & 2: COLLECT & PREPROCESS DATA USING MUSIC21
# ==============================================================================
def get_notes():
    """ Extract all notes and chords from the midi files in the midi_songs directory """
    notes = []

    # Loop through all MIDI files in the folder
    for file in glob.glob("midi_songs/*.mid"):
        try:
            midi = converter.parse(file)
            print(f"Parsing {file}...")
            
            # Filter out instruments to get only piano parts if multi-instrumental
            parts = instrument.partitionByInstrument(midi)
            if parts: 
                notes_to_parse = parts.parts[0].recurse()
            else: 
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    # Represent chords by pitch numbers joined by periods (e.g., 2.4.7)
                    notes.append('.'.join(str(n) for n in element.normalOrder))
        except Exception as e:
            print(f"Skipping corrupt file {file}: {e}")
            
    return notes

def prepare_sequences(notes, n_vocab):
    """ Prepare the sequences used by the Neural Network """
    sequence_length = 100

    # Get all pitch names
    pitchnames = sorted(set(notes))

    # Create a dictionary to map pitches to integers
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))

    network_input = []
    network_output = []

    # Create input sequences and the corresponding outputs
    for i in range(0, len(notes) - sequence_length, 1):
        sequence_in = notes[i:i + sequence_length]
        sequence_out = notes[i + sequence_length]
        
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])

    n_patterns = len(network_input)

    # Reshape the input into a format compatible with LSTM layers
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    # Normalize input
    network_input = network_input / float(n_vocab)

    # One-hot encode the output
    network_output = to_categorical(network_output)

    return network_input, network_output

# ==============================================================================
# REQUIREMENT 3: BUILD A DEEP LEARNING MODEL (LSTM RNN)
# ==============================================================================
def create_network(network_input, n_vocab):
    """ Create the structure of the neural network """
    model = Sequential()
    
    # First LSTM layer with recurrent dropout
    model.add(LSTM(
        256,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    ))
    model.add(Dropout(0.3))
    
    # Second LSTM layer
    model.add(LSTM(512, return_sequences=False))
    model.add(Dropout(0.3))
    
    # Fully connected layer to map features
    model.add(Dense(256))
    model.add(Activation('relu'))
    model.add(Dropout(0.3))
    
    # Output layer using Softmax to get probabilities across the vocabulary
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    
    return model

# ==============================================================================
# REQUIREMENT 4: TRAIN THE MODEL & GENERATE NEW SEQUENCES
# ==============================================================================
def generate_notes(model, network_input, pitchnames, n_vocab):
    """ Generate notes from the neural network based on a sequence of notes """
    # Pick a random sequence from the input as a starting seed
    start = np.random.randint(0, len(network_input)-1)

    int_to_note = dict((number, note) for number, note in enumerate(pitchnames))

    pattern = network_input[start]
    prediction_output = []

    # Generate 500 notes
    for note_index in range(500):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)

        prediction = model.predict(prediction_input, verbose=0)
        
        # Temperature-like or greedy approach: choose index with highest probability
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)

        # Shift the pattern window forward by dropping the first note and adding the new prediction
        pattern = np.append(pattern, index)
        pattern = pattern[1:len(pattern)]

    return prediction_output

# ==============================================================================
# REQUIREMENT 5: CONVERT GENERATED SEQUENCES TO MIDI
# ==============================================================================
def create_midi(prediction_output, filename="output_song.mid"):
    """ Convert the predicted notes back into a usable MIDI file """
    offset = 0
    output_notes = []

    # Create note and chord objects based on the values generated by the model
    for pattern in prediction_output:
        # Pattern is a chord
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        # Pattern is a single note
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        # Increase offset each iteration so that notes don't stack on top of each other
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=filename)
    print(f"🎵 Success! Music sequence saved to {filename}")

# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================
if __name__ == "__main__":
    print("--- Step 1 & 2: Extracting and Processing Notes ---")
    notes = get_notes()
    
    if not notes:
        print("❌ Error: No MIDI files found or parsed. Please add .mid files to 'midi_songs/' directory.")
        exit()

    n_vocab = len(set(notes))
    pitchnames = sorted(set(notes))
    
    network_input, network_output = prepare_sequences(notes, n_vocab)
    
    print("--- Step 3: Building LSTM Architecture ---")
    model = create_network(network_input, n_vocab)
    model.summary()
    
    print("--- Step 4: Training the Network ---")
    # Using 10 epochs for demonstration purposes. Increase to 50+ for authentic music.
    model.fit(network_input, network_output, epochs=10, batch_size=64)
    
    print("--- Step 4: Generating New Music Patterns ---")
    generated_sequence = generate_notes(model, network_input, pitchnames, n_vocab)
    
    print("--- Step 5: Exporting Sequence to Audio File ---")
    create_midi(generated_sequence, "generated_output.mid")
