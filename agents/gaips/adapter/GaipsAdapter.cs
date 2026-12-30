using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using SuecaSolver;

namespace GaipsArenaAdapter
{
    internal static class Program
    {
        private static readonly int[] SmartDefaultDepths = new int[] { 1000, 1000, 1000, 1000, 1000, 4, 4, 3, 3, 3 };

        private static int ParseCard(string token)
        {
            if (token == null || token.Length != 2)
                throw new ArgumentException("Invalid card token: " + token);

            int rank;
            switch (char.ToUpperInvariant(token[0]))
            {
                case '2': rank = 0; break;
                case '3': rank = 1; break;
                case '4': rank = 2; break;
                case '5': rank = 3; break;
                case '6': rank = 4; break;
                case 'Q': rank = 5; break;
                case 'J': rank = 6; break;
                case 'K': rank = 7; break;
                case '7': rank = 8; break;
                case 'A': rank = 9; break;
                default: throw new ArgumentException("Invalid rank in token: " + token);
            }

            int suit;
            switch (char.ToUpperInvariant(token[1]))
            {
                case 'C': suit = 0; break;
                case 'D': suit = 1; break;
                case 'H': suit = 2; break;
                case 'S': suit = 3; break;
                default: throw new ArgumentException("Invalid suit in token: " + token);
            }

            return suit * 10 + rank;
        }

        private static ArtificialPlayer CreatePlayer(string mode, int seat, List<int> hand, int trumpCard, int trumpOwner)
        {
            switch (mode)
            {
                case "random":
                    return new RandomPlayer(seat, hand);
                case "rule":
                    return new RuleBasedPlayer(seat, hand, trumpCard, trumpOwner);
                case "trick":
                    return new TrickPlayer(seat, hand, trumpCard, trumpOwner);
                case "smart":
                    return new SmartPlayer(seat, hand, trumpCard, trumpOwner);
                case "hybrid":
                    return new HybridPlayer(seat, hand, trumpCard, trumpOwner);
                case "rbo":
                    return new RBOPlayer(seat, hand, trumpCard, trumpOwner);
                case "timelimited":
                    return new TimeLimitedPlayer(seat, hand, trumpCard, trumpOwner);
                default:
                    throw new ArgumentException("Unknown GAIPS mode: " + mode);
            }
        }

        /// <summary>
        /// Enforces common search budgets (`time_ms`, `iters`, `worlds`, `depth`) on GAIPS PIMC solvers
        /// without modifying upstream source files.
        /// </summary>
        private static int RunBoundedPimc(
            string mode,
            InformationSet infoSet,
            int timeMs,
            int iters,
            int worlds,
            int depth)
        {
            List<int> possibleMoves = infoSet.GetPossibleMoves();
            if (possibleMoves.Count == 1)
                return possibleMoves[0];

            if (depth == 0)
                return infoSet.RuleBasedDecision();

            int handSize = infoSet.GetHandSize();
            if (handSize < 1) handSize = 1;
            if (handSize > 10) handSize = 10;

            bool useMinMaxOpponents = (mode == "smart" || mode == "timelimited" || (mode == "hybrid" && handSize <= 5));
            int defaultWorlds = (mode == "trick") ? 50 : (mode == "hybrid" ? 5 : 10);

            int maxWorlds;
            if (worlds > 0)
                maxWorlds = worlds;
            else if (iters > 0)
                maxWorlds = Math.Max(1, (iters + possibleMoves.Count - 1) / possibleMoves.Count);
            else if (timeMs > 0)
                maxWorlds = 10000;
            else
                maxWorlds = defaultWorlds;

            int effectiveDepthLimit;
            if (depth > 0)
            {
                int targetTrick = (10 - handSize) + depth;
                effectiveDepthLimit = (targetTrick >= 10) ? 1000 : targetTrick;
            }
            else
            {
                if (mode == "trick")
                    effectiveDepthLimit = 1;
                else if (mode == "rbo" || mode == "hybrid")
                    effectiveDepthLimit = 1000;
                else
                    effectiveDepthLimit = SmartDefaultDepths[handSize - 1];
            }

            Dictionary<int, int> scores = new Dictionary<int, int>(possibleMoves.Count);
            for (int j = 0; j < possibleMoves.Count; j++)
            {
                scores[possibleMoves[j]] = 0;
            }

            Stopwatch sw = Stopwatch.StartNew();
            int effectiveTimeCap = (timeMs > 0) ? timeMs : Sueca.MAX_MILISEC_DELIBERATION;
            int evalsDone = 0;
            int worldsCompleted = 0;

            for (int w = 0; w < maxWorlds; w++)
            {
                if (w >= 1 && sw.ElapsedMilliseconds >= effectiveTimeCap)
                    break;
                if (iters > 0 && evalsDone >= iters)
                    break;

                List<List<int>> playersHands = infoSet.Sample();
                bool completedThisWorld = false;

                for (int j = 0; j < possibleMoves.Count; j++)
                {
                    if (w >= 1 && sw.ElapsedMilliseconds >= effectiveTimeCap)
                        break;
                    if (iters > 0 && evalsDone >= iters)
                        break;

                    int card = possibleMoves[j];
                    PerfectInformationGame game;
                    if (useMinMaxOpponents)
                    {
                        MaxNode p0 = new MaxNode(0, playersHands[0], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        MinNode p1 = new MinNode(1, playersHands[1], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        MaxNode p2 = new MaxNode(2, playersHands[2], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        MinNode p3 = new MinNode(3, playersHands[3], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        game = new PerfectInformationGame(p0, p1, p2, p3, infoSet.Trump, infoSet.GetPastMoves(), infoSet.MyTeamPoints, infoSet.OtherTeamPoints);
                    }
                    else
                    {
                        MaxNode p0 = new MaxNode(0, playersHands[0], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        RuleBasedNode p1 = new RuleBasedNode(1, playersHands[1], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        RuleBasedNode p2 = new RuleBasedNode(2, playersHands[2], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        RuleBasedNode p3 = new RuleBasedNode(3, playersHands[3], infoSet.TrumpCard, infoSet.TrumpPlayerId);
                        game = new PerfectInformationGame(p0, p1, p2, p3, infoSet.Trump, infoSet.GetPastMoves(), infoSet.MyTeamPoints, infoSet.OtherTeamPoints);
                    }

                    int util = game.SampleGame(effectiveDepthLimit, card);
                    scores[card] += util;
                    evalsDone++;
                    completedThisWorld = true;
                }

                if (completedThisWorld)
                    worldsCompleted++;
            }

            sw.Stop();
            if (worldsCompleted == 0)
                return infoSet.RuleBasedDecision();

            int bestCard = possibleMoves[0];
            int bestVal = Int32.MinValue;
            foreach (KeyValuePair<int, int> kv in scores)
            {
                if (kv.Value >= bestVal)
                {
                    bestVal = kv.Value;
                    bestCard = kv.Key;
                }
            }
            return bestCard;
        }

        public static int Main(string[] args)
        {
            string mode = args.Length > 0 ? args[0].ToLowerInvariant() : "hybrid";
            bool debug = args.Length > 1 && args[1] == "--debug";

            TextReader input = Console.In;
            TextWriter protocolOut = Console.Out;
            Console.SetOut(debug ? Console.Error : TextWriter.Null);

            ArtificialPlayer player = null;
            InformationSet mirrorInfoSet = null;
            int mySeat = 0;
            string line;

            while ((line = input.ReadLine()) != null)
            {
                line = line.Trim();
                if (line.Length == 0) continue;

                string[] parts = line.Split(' ');
                string cmd = parts[0];

                if (cmd == "HELLO")
                {
                    protocolOut.WriteLine("READY gaips:" + mode);
                    protocolOut.Flush();
                }
                else if (cmd == "NEW")
                {
                    mySeat = int.Parse(parts[2]);
                    int trumpCard = ParseCard(parts[3]);
                    int trumpOwner = (int.Parse(parts[4]) - mySeat + 4) % 4;
                    List<int> hand = new List<int>(10);
                    for (int i = 6; i < parts.Length; i++)
                    {
                        hand.Add(ParseCard(parts[i]));
                    }
                    player = CreatePlayer(mode, 0, hand, trumpCard, trumpOwner);
                    mirrorInfoSet = new InformationSet(0, new List<int>(hand), trumpCard, trumpOwner);
                }
                else if (cmd == "PLAY")
                {
                    int seat = (int.Parse(parts[1]) - mySeat + 4) % 4;
                    int card = ParseCard(parts[2]);
                    if (player != null)
                        player.AddPlay(seat, card);
                    if (mirrorInfoSet != null)
                        mirrorInfoSet.AddPlay(seat, card);
                }
                else if (cmd == "GO")
                {
                    int timeMs = parts.Length > 1 ? int.Parse(parts[1]) : 0;
                    int iters = 0;
                    int worlds = 0;
                    int depth = -1;
                    for (int k = 2; k < parts.Length; k++)
                    {
                        string tok = parts[k];
                        if (tok.StartsWith("iters=")) int.TryParse(tok.Substring(6), out iters);
                        else if (tok.StartsWith("worlds=")) int.TryParse(tok.Substring(7), out worlds);
                        else if (tok.StartsWith("depth=")) int.TryParse(tok.Substring(6), out depth);
                    }

                    bool hasBudget = (timeMs > 0 || iters > 0 || worlds > 0 || depth >= 0);
                    bool isPimcMode = (mode == "smart" || mode == "trick" || mode == "rbo" || mode == "hybrid" || mode == "timelimited");

                    int chosen = (hasBudget && isPimcMode && mirrorInfoSet != null)
                        ? RunBoundedPimc(mode, mirrorInfoSet, timeMs, iters, worlds, depth)
                        : player.Play();

                    protocolOut.WriteLine("MOVE " + Card.ToString(chosen));
                    protocolOut.Flush();
                }
                else if (cmd == "END")
                {
                    player = null;
                    mirrorInfoSet = null;
                }
                else if (cmd == "QUIT")
                {
                    break;
                }
            }

            return 0;
        }
    }
}
