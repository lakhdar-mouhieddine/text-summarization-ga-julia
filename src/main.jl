# resume automatique extractif par algorithme genetique (exercice ATAL)
#
# lancer depuis le dossier src/ :
#   include("main.jl")
# le texte et les parametres sont dans ../config.toml
# les resultats (resume + courbe) vont dans ../output/

using TextAnalysis, Languages
using Random, LinearAlgebra, Statistics
using Plots, TOML, Dates

const ROOT = normpath(joinpath(@__DIR__, ".."))

# ---- pretraitement TAL

# mots vides francais + lettres seules qui restent apres les elisions (l', d', qu'...)
const STOPWORDS = Set(vcat(stopwords(Languages.French()),
                           ["l", "d", "j", "s", "n", "c", "m", "t", "qu"]))

# lit le texte : une phrase par ligne, on saute les lignes de commentaire (#)
function load_sentences(path::AbstractString)
    lines = strip.(readlines(path))
    return [String(l) for l in lines if !isempty(l) && !startswith(l, "#")]
end

# minuscules, plus de ponctuation, et on enleve les mots vides si demande
function clean_string(s::AbstractString; use_stopwords::Bool = true)
    s = lowercase(s)
    s = replace(s, r"[^\p{L}\p{N}\s]" => " ")   # tout ce qui n'est pas lettre/chiffre -> espace
    mots = split(s)
    if use_stopwords
        mots = filter(m -> !(m in STOPWORDS), mots)
    end
    return join(mots, " ")
end

# phrases -> matrice TF-IDF (une ligne par phrase, une colonne par terme)
function build_tfidf(sentences::Vector{String}; use_stopwords::Bool = true)
    docs = [TokenDocument(clean_string(s; use_stopwords = use_stopwords)) for s in sentences]
    crps = Corpus(docs)
    update_lexicon!(crps)
    dtm = DocumentTermMatrix(crps)
    tfidf = Array(tf_idf(dtm))
    text_vector = vec(mean(tfidf, dims = 1))    # moyenne de chaque colonne = vecteur du texte entier
    return tfidf, text_vector
end

# similarite cosinus (eps pour eviter la division par 0)
cosine_similarity(a::AbstractVector, b::AbstractVector) =
    dot(a, b) / (norm(a) * norm(b) + eps(Float64))

# ---- fonction de fitness
#   f(x) = alpha * sim(x) - |k/n - gamma| - beta * red(x)
#   sim = cosinus entre la moyenne des phrases choisies et le vecteur du texte
#   red = cosinus moyen entre toutes les paires de phrases choisies
function fitness(chromosome::Vector{Int}, tfidf::Matrix{Float64}, text_vector::Vector{Float64};
                 alpha::Float64 = 1.0, beta::Float64 = 0.5, gamma::Float64 = 0.3)::Float64
    sel = findall(==(1), chromosome)
    k = length(sel)
    k == 0 && return -Inf                      # resume vide = aucune valeur
    n = length(chromosome)

    v = vec(mean(tfidf[sel, :], dims = 1))     # vecteur moyen du resume
    sim = cosine_similarity(v, text_vector)

    pen_longueur = abs(k / n - gamma)

    red = 0.0
    if k >= 2                                  # avec une seule phrase il n'y a pas de paire
        s = 0.0
        for a in 1:k-1, b in a+1:k
            s += cosine_similarity(view(tfidf, sel[a], :), view(tfidf, sel[b], :))
        end
        red = s / (k * (k - 1) / 2)
    end
    return alpha * sim - pen_longueur - beta * red
end

# ---- operateurs genetiques

# un point : debut du parent 1 jusqu'a c, fin du parent 2 apres c
function crossover_onepoint(p1::Vector{Int}, p2::Vector{Int})::Vector{Int}
    n = length(p1)
    n < 2 && return copy(p1)
    c = rand(1:n-1)
    return vcat(p1[1:c], p2[c+1:n])
end

# uniforme : chaque bit vient de p1 ou de p2 avec proba 1/2
function crossover_uniform(p1::Vector{Int}, p2::Vector{Int})::Vector{Int}
    return [rand() < 0.5 ? p1[i] : p2[i] for i in eachindex(p1)]
end

# choisit le croisement donne dans la config
function apply_crossover(p1::Vector{Int}, p2::Vector{Int}, type::AbstractString)
    type == "uniform"  && return crossover_uniform(p1, p2)
    type == "onepoint" && return crossover_onepoint(p1, p2)
    error("croisement inconnu : $type (\"uniform\" ou \"onepoint\")")
end

# mutation : avec la proba mutation_rate on inverse un bit tire au hasard
function mutation!(x::Vector{Int}, mutation_rate::Float64)
    if rand() < mutation_rate
        i = rand(1:length(x))
        x[i] = 1 - x[i]
    end
    return x
end

# ---- algorithme genetique
function genetic_algorithm(tfidf::Matrix{Float64}, text_vector::Vector{Float64}, cfg::Dict)
    pop_size      = cfg["ga"]["pop_size"]
    generations   = cfg["ga"]["generations"]
    mutation_rate = Float64(cfg["ga"]["mutation_rate"])
    elite_ratio   = Float64(cfg["ga"]["elite_ratio"])
    crossover     = cfg["ga"]["crossover"]
    alpha = Float64(cfg["fitness"]["alpha"])
    beta  = Float64(cfg["fitness"]["beta"])
    gamma = Float64(cfg["fitness"]["gamma"])
    conv_on   = cfg["convergence"]["enabled"]
    patience  = cfg["convergence"]["patience"]
    min_delta = Float64(cfg["convergence"]["min_delta"])

    n = size(tfidf, 1)
    f(x) = fitness(x, tfidf, text_vector; alpha = alpha, beta = beta, gamma = gamma)

    # population de depart : chaque bit tire au hasard dans {0,1}
    population = [rand(0:1, n) for _ in 1:pop_size]
    best_individu = zeros(Int, n)
    best_score = -Inf
    history = Float64[]
    stagnation = 0
    n_elite = max(2, round(Int, elite_ratio * pop_size))

    for gen in 1:generations
        # evaluation
        scores = [f(x) for x in population]
        ibest = argmax(scores)
        if scores[ibest] > best_score + min_delta
            best_score = scores[ibest]
            best_individu = copy(population[ibest])
            stagnation = 0
        else
            stagnation += 1
        end
        push!(history, best_score)

        # arret si plus d'amelioration depuis patience generations
        conv_on && stagnation >= patience && break
        gen == generations && break

        # elitisme : on garde les meilleurs
        ordre = sortperm(scores, rev = true)
        elites = [population[i] for i in ordre[1:min(n_elite, pop_size)]]

        # on complete avec des enfants de deux elites tirees au hasard
        nouvelle = [copy(e) for e in elites]
        while length(nouvelle) < pop_size
            p1 = elites[rand(1:length(elites))]
            p2 = elites[rand(1:length(elites))]
            enfant = apply_crossover(p1, p2, crossover)
            mutation!(enfant, mutation_rate)
            push!(nouvelle, enfant)
        end
        population = nouvelle
    end
    return best_individu, best_score, history
end

# ---- programme principal

function main(; cfg_path = joinpath(ROOT, "config.toml"), save = true)
    cfg = TOML.parsefile(cfg_path)
    input = joinpath(ROOT, cfg["input_file"])
    use_sw = cfg["nlp"]["use_stopwords"]

    sentences = load_sentences(input)
    n = length(sentences)
    tfidf, text_vector = build_tfidf(sentences; use_stopwords = use_sw)

    t = @elapsed best, score, history = genetic_algorithm(tfidf, text_vector, cfg)

    # baseline Lead-3 : les 3 premieres phrases
    fit_kw = (alpha = Float64(cfg["fitness"]["alpha"]), beta = Float64(cfg["fitness"]["beta"]),
              gamma = Float64(cfg["fitness"]["gamma"]))
    lead3 = [i <= 3 ? 1 : 0 for i in 1:n]
    score_lead3 = fitness(lead3, tfidf, text_vector; fit_kw...)

    sel = findall(==(1), best)
    gain = score - score_lead3

    stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    lignes = String[]
    push!(lignes, "="^72)
    push!(lignes, "  Résumé automatique par extraction — metaATAL")
    push!(lignes, "  Généré le : " * Dates.format(now(), "dd/mm/yyyy HH:MM:SS"))
    push!(lignes, "  Texte     : " * cfg["input_file"])
    push!(lignes, "="^72, "")
    push!(lignes, "[ Configuration ]")
    push!(lignes, "  Croisement       : " * cfg["ga"]["crossover"])
    push!(lignes, "  Stopwords        : " * string(use_sw))
    push!(lignes, "  Pop. size        : " * string(cfg["ga"]["pop_size"]))
    push!(lignes, "  Générations max  : " * string(cfg["ga"]["generations"]))
    push!(lignes, "  Taux mutation    : " * string(cfg["ga"]["mutation_rate"]))
    push!(lignes, "  Élite ratio      : " * string(cfg["ga"]["elite_ratio"]))
    push!(lignes, "  α / β / γ        : $(fit_kw.alpha) / $(fit_kw.beta) / $(fit_kw.gamma)")
    push!(lignes, "  Convergence      : $(cfg["convergence"]["enabled"])  patience=$(cfg["convergence"]["patience"])  min_delta=$(cfg["convergence"]["min_delta"])")
    push!(lignes, "", "[ Statistiques ]")
    push!(lignes, "  Phrases totales      : $n")
    push!(lignes, "  Phrases sélectionnées: $(length(sel))  ($(round(100 * length(sel) / n, digits = 1))%)")
    push!(lignes, "  Score fitness final  : $(round(score, digits = 6))")
    push!(lignes, "  Générations réelles  : $(length(history))")
    push!(lignes, "  Temps de calcul      : $(round(t, digits = 3)) s")
    push!(lignes, "  Score baseline Lead-3: $(round(score_lead3, digits = 6))")
    pct = score_lead3 != 0 ? "  (" * (gain >= 0 ? "+" : "") * string(round(100 * gain / abs(score_lead3), digits = 1)) * "%)" : ""
    push!(lignes, "  Gain GA vs baseline  : " * (gain >= 0 ? "+" : "") * string(round(gain, digits = 6)) * pct)
    push!(lignes, "", "[ Résumé baseline Lead-3 ]", "-"^72)
    append!(lignes, sentences[1:min(3, n)])
    push!(lignes, "-"^72, "", "[ Résumé GA ]", "-"^72)
    append!(lignes, sentences[sel])
    push!(lignes, "-"^72)
    texte = join(lignes, "\n") * "\n"
    print(texte)

    if save
        mkpath(joinpath(ROOT, "output"))
        write(joinpath(ROOT, "output", "resume_$stamp.txt"), texte)
        p = plot(1:length(history), history, lw = 2, label = "Meilleur fitness",
                 xlabel = "Générations", ylabel = "Fitness (meilleur individu)",
                 title = "Extractive Text Summarization by GA — convergence",
                 legend = :bottomright, size = (800, 450))
        hline!(p, [score_lead3], ls = :dash, lw = 2, label = "Baseline Lead-3")
        savefig(p, joinpath(ROOT, "output", "convergence_$stamp.png"))
        println("-> resultats dans output/resume_$stamp.txt et output/convergence_$stamp.png")
    end
    return (best = best, score = score, history = history, sentences = sentences,
            score_lead3 = score_lead3, temps = t)
end

# on lance main() a l'include, sauf si on charge juste les fonctions (scripts d'experimentation)
get(ENV, "METAATAL_NO_MAIN", "0") == "1" || main()
